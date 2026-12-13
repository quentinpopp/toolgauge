// Package mcp is a minimal Model Context Protocol server over stdio.
//
// It implements the part of the protocol a tool server needs: the
// initialize handshake, tools/list, tools/call, ping, cancellation and
// progress notifications. Messages are newline-delimited JSON-RPC 2.0, as in
// the MCP stdio transport. Nothing but protocol messages may be written to
// the output; logs go elsewhere.
package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strconv"
	"sync"
)

// ProtocolVersion is the newest protocol revision this server implements.
const ProtocolVersion = "2025-06-18"

// supported lists the revisions this server can speak. The differences
// between them do not affect the subset implemented here.
var supported = map[string]bool{"2024-11-05": true, "2025-03-26": true, ProtocolVersion: true}

// Tool is one tool the server offers.
type Tool struct {
	Name        string
	Title       string
	Description string
	// InputSchema is a JSON Schema object for the arguments.
	InputSchema map[string]any
	// Annotations are hints for the client, such as readOnlyHint.
	Annotations map[string]any
	// Handler runs the tool. A returned error is reported to the model as a
	// tool error (isError), not as a protocol error, so the model can read it
	// and correct its call.
	Handler func(ctx context.Context, args json.RawMessage) (Result, error)
}

// Result is what a tool call returns.
type Result struct {
	Text string
	// Structured is optional machine-readable output (structuredContent).
	Structured any
	IsError    bool
}

// Server dispatches requests to tools.
type Server struct {
	Name         string
	Version      string
	Instructions string
	tools        []Tool
	byName       map[string]int
}

// Add registers a tool. Names must be unique.
func (s *Server) Add(t Tool) {
	if s.byName == nil {
		s.byName = map[string]int{}
	}
	if _, dup := s.byName[t.Name]; dup {
		panic("mcp: duplicate tool " + t.Name)
	}
	s.byName[t.Name] = len(s.tools)
	s.tools = append(s.tools, t)
}

// JSON-RPC error codes.
const (
	codeParse          = -32700
	codeInvalidRequest = -32600
	codeMethodNotFound = -32601
	codeInvalidParams  = -32602
)

type message struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   json.RawMessage `json:"error,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

// session is the state of one connection.
type session struct {
	s   *Server
	out io.Writer
	wmu sync.Mutex

	mu       sync.Mutex
	inflight map[string]context.CancelFunc
	// cancelled holds requests the client cancelled; they get no answer.
	cancelled map[string]bool
	wg        sync.WaitGroup
}

// Serve reads requests from r and writes responses to w until r ends or ctx
// is cancelled. Tool calls run concurrently, so a long run does not block
// ping or cancellation. When the input ends, running calls are cancelled,
// Serve waits for them and still writes their results: a client that sends
// a request and closes its end, as a shell pipe does, gets its answer.
func (s *Server) Serve(ctx context.Context, r io.Reader, w io.Writer) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	ss := &session{s: s, out: w, inflight: map[string]context.CancelFunc{}, cancelled: map[string]bool{}}
	defer ss.wg.Wait()
	defer cancel() // runs before Wait: stop calls still running when input ends

	// Reading happens in its own goroutine so that cancelling ctx (Ctrl-C)
	// ends Serve even while it waits for input.
	type read struct {
		line []byte
		err  error
	}
	lines := make(chan read)
	go func() {
		br := bufio.NewReader(r)
		for {
			line, err := br.ReadBytes('\n')
			select {
			case lines <- read{line, err}:
			case <-ctx.Done():
				return
			}
			if err != nil {
				return
			}
		}
	}()
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case in := <-lines:
			if line := bytes.TrimSpace(in.line); len(line) > 0 {
				ss.handle(ctx, line)
			}
			if errors.Is(in.err, io.EOF) {
				return nil
			}
			if in.err != nil {
				return in.err
			}
		}
	}
}

func (ss *session) handle(ctx context.Context, line []byte) {
	if line[0] == '[' {
		// Batches were removed from the protocol in 2025-06-18.
		ss.replyError(json.RawMessage("null"), codeInvalidRequest, "batches are not supported")
		return
	}
	var m message
	if err := json.Unmarshal(line, &m); err != nil {
		ss.replyError(json.RawMessage("null"), codeParse, "invalid JSON")
		return
	}
	if m.Method == "" {
		return // a response to a request we never send, or junk: ignore
	}
	if len(m.ID) == 0 {
		ss.notification(m)
		return
	}
	switch m.Method {
	case "initialize":
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		_ = json.Unmarshal(m.Params, &p)
		v := ProtocolVersion
		if supported[p.ProtocolVersion] {
			v = p.ProtocolVersion
		}
		res := map[string]any{
			"protocolVersion": v,
			"capabilities":    map[string]any{"tools": map[string]any{"listChanged": false}},
			"serverInfo":      map[string]any{"name": ss.s.Name, "version": ss.s.Version},
		}
		if ss.s.Instructions != "" {
			res["instructions"] = ss.s.Instructions
		}
		ss.reply(m.ID, res)
	case "ping":
		ss.reply(m.ID, map[string]any{})
	case "tools/list":
		list := make([]map[string]any, 0, len(ss.s.tools))
		for _, t := range ss.s.tools {
			d := map[string]any{"name": t.Name, "description": t.Description, "inputSchema": t.InputSchema}
			if t.Title != "" {
				d["title"] = t.Title
			}
			if t.Annotations != nil {
				d["annotations"] = t.Annotations
			}
			list = append(list, d)
		}
		ss.reply(m.ID, map[string]any{"tools": list})
	case "tools/call":
		ss.call(ctx, m)
	default:
		ss.replyError(m.ID, codeMethodNotFound, "method not found: "+m.Method)
	}
}

func (ss *session) notification(m message) {
	if m.Method != "notifications/cancelled" {
		return // notifications/initialized and others need no action
	}
	var p struct {
		RequestID json.RawMessage `json:"requestId"`
	}
	if json.Unmarshal(m.Params, &p) != nil {
		return
	}
	ss.mu.Lock()
	cancel := ss.inflight[idKey(p.RequestID)]
	if cancel != nil {
		ss.cancelled[idKey(p.RequestID)] = true
	}
	ss.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (ss *session) call(ctx context.Context, m message) {
	var p struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
		Meta      struct {
			ProgressToken json.RawMessage `json:"progressToken"`
		} `json:"_meta"`
	}
	if err := json.Unmarshal(m.Params, &p); err != nil {
		ss.replyError(m.ID, codeInvalidParams, "invalid params")
		return
	}
	i, ok := ss.s.byName[p.Name]
	if !ok {
		ss.replyError(m.ID, codeInvalidParams, "unknown tool: "+p.Name)
		return
	}
	if len(p.Arguments) == 0 || string(p.Arguments) == "null" {
		p.Arguments = json.RawMessage("{}")
	}
	key := idKey(m.ID)
	cctx, cancel := context.WithCancel(ctx)
	if len(p.Meta.ProgressToken) > 0 {
		cctx = context.WithValue(cctx, progressKey{}, progressSink{ss: ss, token: p.Meta.ProgressToken})
	}
	ss.mu.Lock()
	ss.inflight[key] = cancel
	ss.mu.Unlock()
	ss.wg.Add(1)
	go func() {
		defer ss.wg.Done()
		defer cancel()
		res, err := runHandler(cctx, ss.s.tools[i].Handler, p.Arguments)
		if err != nil {
			res = Result{Text: err.Error(), IsError: true}
		}
		ss.mu.Lock()
		delete(ss.inflight, key)
		byClient := ss.cancelled[key]
		delete(ss.cancelled, key)
		ss.mu.Unlock()
		if byClient {
			return // the protocol says not to answer a cancelled request
		}
		out := map[string]any{
			"content": []map[string]any{{"type": "text", "text": res.Text}},
			"isError": res.IsError,
		}
		if res.Structured != nil {
			// The text block carries a readable table rather than this JSON
			// serialised, which the spec suggests for old clients: the model
			// reads the table better, and both carry the same result.
			out["structuredContent"] = res.Structured
		}
		ss.reply(m.ID, out)
	}()
}

// runHandler turns a panic in a tool into a tool error instead of taking the
// whole server down.
func runHandler(ctx context.Context, h func(context.Context, json.RawMessage) (Result, error), args json.RawMessage) (res Result, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("internal error: %v", r)
		}
	}()
	return h(ctx, args)
}

func (ss *session) reply(id json.RawMessage, result any) {
	ss.write(map[string]any{"jsonrpc": "2.0", "id": id, "result": result})
}

func (ss *session) replyError(id json.RawMessage, code int, msg string) {
	ss.write(map[string]any{"jsonrpc": "2.0", "id": id, "error": rpcError{Code: code, Message: msg}})
}

func (ss *session) write(v any) {
	b, err := json.Marshal(v)
	if err != nil {
		b, _ = json.Marshal(map[string]any{"jsonrpc": "2.0", "id": nil,
			"error": rpcError{Code: -32603, Message: "cannot encode response"}})
	}
	ss.wmu.Lock()
	defer ss.wmu.Unlock()
	ss.out.Write(append(b, '\n'))
}

type progressKey struct{}

type progressSink struct {
	ss    *session
	token json.RawMessage
}

// Progress reports progress of the current tool call to the client, if the
// client asked for it with a progress token; otherwise it does nothing.
// progress must increase with every call.
func Progress(ctx context.Context, progress, total float64, msg string) {
	p, ok := ctx.Value(progressKey{}).(progressSink)
	if !ok {
		return
	}
	params := map[string]any{"progressToken": p.token, "progress": progress}
	if total > 0 {
		params["total"] = total
	}
	if msg != "" {
		params["message"] = msg
	}
	p.ss.write(map[string]any{"jsonrpc": "2.0", "method": "notifications/progress", "params": params})
}

// DecodeArgs decodes tool arguments strictly: unknown fields are errors, so
// a misspelt argument is reported instead of silently ignored.
func DecodeArgs(args json.RawMessage, v any) error {
	d := json.NewDecoder(bytes.NewReader(args))
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return fmt.Errorf("invalid arguments: %w", err)
	}
	return nil
}

// idKey identifies a request ID independent of how it is written, so a
// cancellation that writes 1 as 1.0 or adds spaces still finds the request.
func idKey(raw json.RawMessage) string {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return "raw:" + string(raw)
	}
	switch v := v.(type) {
	case string:
		return "s:" + v
	case float64:
		return "n:" + strconv.FormatFloat(v, 'g', -1, 64)
	}
	return "raw:" + string(bytes.TrimSpace(raw))
}
