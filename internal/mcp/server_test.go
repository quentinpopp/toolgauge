package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"testing"
	"time"
)

// client talks to a server over pipes, like an MCP host does over stdio.
type client struct {
	t    *testing.T
	in   *io.PipeWriter
	out  *bufio.Scanner
	done chan error
}

func start(t *testing.T, s *Server) *client {
	t.Helper()
	inR, inW := io.Pipe()
	outR, outW := io.Pipe()
	c := &client{t: t, in: inW, out: bufio.NewScanner(outR), done: make(chan error, 1)}
	c.out.Buffer(make([]byte, 1<<20), 1<<20)
	go func() {
		c.done <- s.Serve(context.Background(), inR, outW)
		outW.Close()
	}()
	t.Cleanup(func() { inW.Close() })
	return c
}

func (c *client) send(msg string) {
	c.t.Helper()
	if _, err := io.WriteString(c.in, msg+"\n"); err != nil {
		c.t.Fatal(err)
	}
}

func (c *client) recv() map[string]any {
	c.t.Helper()
	got := make(chan map[string]any, 1)
	go func() {
		if !c.out.Scan() {
			got <- nil
			return
		}
		var m map[string]any
		if err := json.Unmarshal(c.out.Bytes(), &m); err != nil {
			c.t.Errorf("server wrote invalid JSON %q: %v", c.out.Text(), err)
		}
		got <- m
	}()
	select {
	case m := <-got:
		if m == nil {
			c.t.Fatal("server closed its output")
		}
		return m
	case <-time.After(5 * time.Second):
		c.t.Fatal("no message from server")
		return nil
	}
}

func testServer() *Server {
	s := &Server{Name: "test", Version: "1", Instructions: "hi"}
	s.Add(Tool{
		Name: "echo", Description: "Echo the text.",
		InputSchema: map[string]any{"type": "object"},
		Handler: func(_ context.Context, raw json.RawMessage) (Result, error) {
			var a struct {
				Text string `json:"text"`
			}
			if err := DecodeArgs(raw, &a); err != nil {
				return Result{}, err
			}
			return Result{Text: a.Text, Structured: map[string]any{"len": len(a.Text)}}, nil
		},
	})
	s.Add(Tool{
		Name: "fail", InputSchema: map[string]any{"type": "object"},
		Handler: func(context.Context, json.RawMessage) (Result, error) { return Result{}, errors.New("boom") },
	})
	s.Add(Tool{
		Name: "panic", InputSchema: map[string]any{"type": "object"},
		Handler: func(context.Context, json.RawMessage) (Result, error) { panic("oops") },
	})
	s.Add(Tool{
		Name: "slow", InputSchema: map[string]any{"type": "object"},
		Handler: func(ctx context.Context, _ json.RawMessage) (Result, error) {
			for i := 1; i <= 2; i++ {
				Progress(ctx, float64(i), 10, "step")
			}
			<-ctx.Done()
			return Result{}, ctx.Err()
		},
	})
	return s
}

func TestInitializeNegotiatesVersion(t *testing.T) {
	c := start(t, testServer())
	c.send(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}`)
	r := c.recv()["result"].(map[string]any)
	if r["protocolVersion"] != "2025-03-26" || r["instructions"] != "hi" {
		t.Errorf("got %v", r)
	}
	c.send(`{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1999-01-01"}}`)
	if v := c.recv()["result"].(map[string]any)["protocolVersion"]; v != ProtocolVersion {
		t.Errorf("unknown version must get ours, got %v", v)
	}
}

func TestListAndCall(t *testing.T) {
	c := start(t, testServer())
	c.send(`{"jsonrpc":"2.0","method":"notifications/initialized"}`) // no reply expected
	c.send(`{"jsonrpc":"2.0","id":"a","method":"tools/list"}`)
	m := c.recv()
	if m["id"] != "a" {
		t.Fatalf("string ids must be echoed, got %v", m)
	}
	if tools := m["result"].(map[string]any)["tools"].([]any); len(tools) != 4 {
		t.Errorf("tools = %v", tools)
	}
	c.send(`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"echo","arguments":{"text":"hello"}}}`)
	r := c.recv()["result"].(map[string]any)
	if r["isError"] != false || r["content"].([]any)[0].(map[string]any)["text"] != "hello" ||
		r["structuredContent"].(map[string]any)["len"] != 5.0 {
		t.Errorf("got %v", r)
	}
}

func TestToolErrorsAreResults(t *testing.T) {
	c := start(t, testServer())
	for _, tc := range []struct{ call, want string }{
		{`{"name":"fail"}`, "boom"},
		{`{"name":"panic"}`, "internal error: oops"},
		{`{"name":"echo","arguments":{"txt":"x"}}`, `unknown field "txt"`},
	} {
		c.send(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":` + tc.call + `}`)
		r := c.recv()["result"].(map[string]any)
		text := r["content"].([]any)[0].(map[string]any)["text"].(string)
		if r["isError"] != true || !strings.Contains(text, tc.want) {
			t.Errorf("%s: got %v", tc.call, r)
		}
	}
}

func TestProtocolErrors(t *testing.T) {
	c := start(t, testServer())
	for _, tc := range []struct {
		msg  string
		code float64
	}{
		{`not json`, codeParse},
		{`[{"jsonrpc":"2.0","id":1,"method":"ping"}]`, codeInvalidRequest},
		{`{"jsonrpc":"2.0","id":1,"method":"resources/list"}`, codeMethodNotFound},
		{`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"nope"}}`, codeInvalidParams},
	} {
		c.send(tc.msg)
		m := c.recv()
		if e, ok := m["error"].(map[string]any); !ok || e["code"] != tc.code {
			t.Errorf("%s: got %v", tc.msg, m)
		}
	}
	c.send(`{"jsonrpc":"2.0","id":9,"method":"ping"}`)
	if m := c.recv(); m["id"] != 9.0 || m["result"] == nil {
		t.Errorf("server must keep working after errors, got %v", m)
	}
}

func TestProgressAndCancel(t *testing.T) {
	c := start(t, testServer())
	c.send(`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"slow","_meta":{"progressToken":"tok"}}}`)
	for i := 1; i <= 2; i++ {
		m := c.recv()
		p := m["params"].(map[string]any)
		if m["method"] != "notifications/progress" || p["progressToken"] != "tok" || p["progress"] != float64(i) {
			t.Fatalf("got %v", m)
		}
	}
	c.send(`{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}`)
	// A cancelled request gets no answer; the next message is the ping's.
	c.send(`{"jsonrpc":"2.0","id":8,"method":"ping"}`)
	if m := c.recv(); m["id"] != 8.0 {
		t.Errorf("cancelled call must not be answered, got %v", m)
	}
}

func TestEndOfInputCancelsRunningCalls(t *testing.T) {
	c := start(t, testServer())
	c.send(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"slow"}}`)
	c.send(`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"echo","arguments":{"text":"x"}}}`)
	c.in.Close()
	// Both calls are still answered: the slow one with its cancellation, so
	// a pipe like "printf ... | toolgauge mcp" does not lose answers.
	ids := map[float64]bool{}
	for range 2 {
		ids[c.recv()["id"].(float64)] = true
	}
	if !ids[1] || !ids[2] {
		t.Errorf("answered ids = %v", ids)
	}
	select {
	case err := <-c.done:
		if err != nil {
			t.Errorf("Serve: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Serve did not return after the input closed")
	}
}

func TestCancelMatchesIDWrittenDifferently(t *testing.T) {
	c := start(t, testServer())
	c.send(`{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"slow"}}`)
	c.send(`{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7.0}}`)
	c.send(`{"jsonrpc":"2.0","id":8,"method":"ping"}`)
	if m := c.recv(); m["id"] != 8.0 {
		t.Errorf("7.0 must cancel request 7, got %v", m)
	}
	if idKey([]byte(`"7"`)) == idKey([]byte(`7`)) {
		t.Error("string and number ids must stay distinct")
	}
}
