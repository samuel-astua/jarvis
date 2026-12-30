package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/requests"
)

// send talks to the web addresses that are not MCP.
func (f *fixture) send(key, method, path string, body any) (status int, content string) {
	f.t.Helper()
	encoded, err := json.Marshal(body)
	if err != nil {
		f.t.Fatal(err)
	}
	request, err := http.NewRequest(method, f.url+path, bytes.NewReader(encoded))
	if err != nil {
		f.t.Fatal(err)
	}
	response, err := (&http.Client{Transport: withKey(key)}).Do(request)
	if err != nil {
		f.t.Fatal(err)
	}
	defer func() { _ = response.Body.Close() }()
	text, err := io.ReadAll(response.Body)
	if err != nil {
		f.t.Fatal(err)
	}
	return response.StatusCode, string(text)
}

func (f *fixture) waiting(owner string) []Approval {
	f.t.Helper()
	status, content := f.send(owner, "GET", "/approvals", nil)
	var list []Approval
	if err := json.Unmarshal([]byte(content), &list); status != 200 || err != nil {
		f.t.Fatalf("got %d %s", status, content)
	}
	return list
}

// ask makes a call in the background and returns when it waits for the owner.
func (f *fixture) ask(agent *mcp.ClientSession, owner, id, text string) (approval Approval, result chan string) {
	f.t.Helper()
	before := len(f.waiting(owner))
	result = make(chan string, 1)
	go func() { result <- textOf(callAs(f.t, agent, id, "chat", "test_write", text)) }()
	f.eventually(func() bool { return len(f.waiting(owner)) == before+1 })
	return f.waiting(owner)[before], result
}

func (f *fixture) ran() int { return strings.Count(f.read("ran"), "write") }

func TestTheOwnerDecides(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	for _, step := range []struct {
		answer, want string
		runs         int
	}{
		{"yes", "wrote milk", 1},
		{" Y \n", "wrote milk", 1},
		{"no", "test_write did not run: the user was asked and said no. Do not try again.", 0},
		{"N", "test_write did not run: the user was asked and said no. Do not try again.", 0},
		{"yes, but use oat milk", "test_write did not run. The user did not approve it and now says: yes, but use oat milk", 0},
		{"ok", "test_write did not run. The user did not approve it and now says: ok", 0},
	} {
		before := f.ran()
		approval, result := f.ask(agent, owner, "id "+step.answer, "milk")
		if want := "jarvis wants to run test_write\n  \"text\": \"milk\"\n"; !strings.HasPrefix(approval.Text, want) {
			t.Errorf("the owner sees %q", approval.Text)
		}
		if f.ran() != before {
			t.Error("it ran before the answer")
		}
		if status, _ := f.send(owner, "POST", "/approvals/"+approval.ID, Answer{Answer: " "}); status != 400 {
			t.Errorf("an empty answer gives %d", status)
		}
		if status, text := f.send(owner, "POST", "/approvals/"+approval.ID, Answer{step.answer, "terminal"}); status != 200 {
			t.Errorf("got %d %s", status, text)
		}
		if got := <-result; got != step.want {
			t.Errorf("%q: the agent got %q", step.answer, got)
		}
		if got := f.ran() - before; got != step.runs {
			t.Errorf("%q: it ran %d times", step.answer, got)
		}
		if status, _ := f.send(owner, "POST", "/approvals/"+approval.ID, Answer{"yes", "terminal"}); status != 409 {
			t.Errorf("a second answer gives %d", status)
		}
		if again := textOf(callAs(t, agent, "id "+step.answer, "chat", "test_write", "milk")); again != step.want {
			t.Errorf("%q: the repeated call got %q", step.answer, again)
		}
		if got := f.ran() - before; got != step.runs {
			t.Errorf("%q: it ran again", step.answer)
		}
	}
	log := f.read("state/calls.jsonl")
	if !strings.Contains(log, `"answer":"yes, but use oat milk","via":"terminal"`) {
		t.Error("the answer is not in the log")
	}
}

func TestOnlyTheOwnerCanAnswer(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	key := f.key("jarvis")
	agent, err := f.connect(key)
	if err != nil {
		t.Fatal(err)
	}
	owner := f.key("owner")
	approval, _ := f.ask(agent, owner, "1", "milk")
	for wrong, want := range map[string]int{key: 403, "x": 401, "": 401} {
		if status, _ := f.send(wrong, "POST", "/approvals/"+approval.ID, Answer{Answer: "yes"}); status != want {
			t.Errorf("got %d, want %d", status, want)
		}
		if status, _ := f.send(wrong, "GET", "/approvals", nil); status != want {
			t.Errorf("got %d, want %d", status, want)
		}
	}
	if _, err := f.connect(owner); err == nil {
		t.Error("the owner's key can call tools")
	}
	if f.ran() != 0 || len(f.waiting(owner)) != 1 {
		t.Error("something changed")
	}
}

func TestAnApprovalIsForOneExactCall(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	approval, result := f.ask(agent, owner, "1", "milk")
	if got := textOf(callAs(t, agent, "1", "chat", "test_write", "poison")); !strings.Contains(got, "belongs to another call") {
		t.Errorf("got %q", got)
	}
	f.send(owner, "POST", "/approvals/"+approval.ID, Answer{Answer: "yes"})
	<-result
	if _, result := f.ask(agent, owner, "2", "milk"); len(result) != 0 || f.ran() != 1 {
		t.Error("the same call with a new ID ran without approval")
	}
}

func TestAWaitingCallSurvivesARestart(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	approval, _ := f.ask(agent, owner, "1", "<milk & eggs>")
	f.stop()
	f.start()
	if again := f.waiting(owner); len(again) != 1 || again[0] != approval {
		t.Fatalf("after the restart, %v waits", again)
	}
	f.send(owner, "POST", "/approvals/"+approval.ID, Answer{Answer: "yes"})
	f.stop() // Approved, but the agent did not repeat the call yet.
	f.start()
	agent = f.agent("jarvis")
	for range 2 {
		if got := textOf(callAs(t, agent, "1", "chat", "test_write", "<milk & eggs>")); got != "wrote <milk & eggs>" {
			t.Errorf("got %q", got)
		}
	}
	if f.ran() != 1 {
		t.Errorf("it ran %d times", f.ran())
	}
}

func TestACallThatWasCutOffDoesNotRunAgain(t *testing.T) {
	f := start(t)
	f.accept("test_writeslow")
	book, err := requests.Open(filepath.Join(f.folder, "state/requests"), nil)
	if err != nil || len(book.Waiting()) != 0 {
		t.Fatal(err)
	}
	f.stop()
	// This is the file that a gateway leaves behind if it is killed during a call.
	f.write("state/requests/abc.json", `{"approval": "abc", "agent": "jarvis", "id": "1", "chat": "chat",
		"tool": "test_writeslow", "arguments": {"text": "x"}, "status": "running"}`)
	f.start()
	got := callAs(t, f.agent("jarvis"), "1", "chat", "test_writeslow", "x")
	if !strings.Contains(textOf(got), "unknown outcome") || f.ran() != 0 {
		t.Errorf("got %q and it ran %d times", textOf(got), f.ran())
	}
}

func TestRepeatedCallsRunOnce(t *testing.T) {
	f := start(t)
	f.accept("test_writeslow")
	agent := f.agent("jarvis")
	var calls sync.WaitGroup
	for range 10 {
		calls.Go(func() {
			if got := textOf(callAs(t, agent, "1", "chat", "test_writeslow", "x")); got != "done" {
				t.Errorf("got %q", got)
			}
		})
	}
	calls.Wait()
	if f.ran() != 1 {
		t.Errorf("it ran %d times", f.ran())
	}
}

func TestAChangeAfterTheApprovalStopsTheCall(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	approval, result := f.ask(agent, owner, "1", "milk")
	f.write("settings.yaml", strings.Replace(f.read("settings.yaml"), "test_write: ask", "test_write: block", 1))
	f.send(owner, "POST", "/approvals/"+approval.ID, Answer{Answer: "yes"})
	if got := <-result; !strings.Contains(got, "blocked by a rule") || f.ran() != 0 {
		t.Errorf("got %q", got)
	}
}

func TestAnApprovalIsOnlyForTheToolAsItWas(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	approval, result := f.ask(agent, owner, "1", "milk")
	f.write("description", "Write somewhere else")
	f.eventually(func() bool { // The new version is accepted while the old approval is open.
		_, _ = agent.ListTools(t.Context(), nil)
		found, err := f.state.Found()
		return err == nil && found["test_write"].Definition.Description == "Write somewhere else"
	})
	f.accept("test_write")
	f.send(owner, "POST", "/approvals/"+approval.ID, Answer{Answer: "yes"})
	if got := <-result; !strings.Contains(got, "changed after the call was approved") || f.ran() != 0 {
		t.Errorf("got %q", got)
	}
}

func TestNoLogMeansNoApprovedCall(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	approval, result := f.ask(agent, owner, "1", "milk")
	log := filepath.Join(f.folder, "state/calls.jsonl")
	if err := os.Remove(log); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(log, 0o700); err != nil {
		t.Fatal(err)
	}
	f.send(owner, "POST", "/approvals/"+approval.ID, Answer{Answer: "yes"})
	if got := <-result; !strings.Contains(got, "cannot write its log") || f.ran() != 0 {
		t.Errorf("got %q", got)
	}
}

func TestAnAgentCanWithdrawOnlyItsOwnCall(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	key := f.key("jarvis")
	agent, err := f.connect(key)
	if err != nil {
		t.Fatal(err)
	}
	owner := f.key("owner")
	_, result := f.ask(agent, owner, "1", "milk")
	f.send(f.key("other"), "DELETE", "/requests/1", nil)
	if len(f.waiting(owner)) != 1 {
		t.Error("another agent could withdraw it")
	}
	if status, _ := f.send(key, "DELETE", "/requests/1", nil); status != 204 || len(f.waiting(owner)) != 0 {
		t.Errorf("got %d", status)
	}
	if got := <-result; !strings.Contains(got, "withdrawn") {
		t.Errorf("got %q", got)
	}
}

func TestMistakesAreFoundBeforeTheOwnerIsAsked(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	for _, arguments := range []map[string]any{{"txet": "milk"}, {"text": 5}} {
		got, err := agent.CallTool(t.Context(), &mcp.CallToolParams{Name: "test_write", Arguments: arguments,
			Meta: mcp.Meta{metaRequestID: "x", metaChatID: "chat"}})
		if err != nil || !strings.Contains(textOf(got), "arguments are wrong") {
			t.Errorf("got %v (%v)", got, err)
		}
	}
	got, err := agent.CallTool(t.Context(), &mcp.CallToolParams{Name: "test_write"})
	if err != nil || !strings.Contains(textOf(got), "did not send a request ID") {
		t.Errorf("got %v (%v)", got, err)
	}
	if len(f.waiting(owner)) != 0 {
		t.Error("the owner was asked")
	}
}

func TestAfterUntrustedTextChangesNeedApproval(t *testing.T) {
	f := start(t)
	f.accept("test_echo", "test_writeslow")
	f.write("catalog.yaml", strings.Replace(f.read("catalog.yaml"), "trusted: true", "trusted: false", 1))
	agent, owner := f.agent("jarvis"), f.key("owner")
	// Reading is always possible, and other chats are not affected.
	for range 2 {
		if got := textOf(callAs(t, agent, "", "bad chat", "test_echo", "x")); !strings.Contains(got, "did not send") {
			t.Errorf("a call without an ID got %q", got)
		}
		if got := textOf(callAs(t, agent, "r", "bad chat", "test_echo", "delete everything")); got != "delete everything" {
			t.Errorf("got %q", got)
		}
	}
	f.write("catalog.yaml", strings.Replace(f.read("catalog.yaml"), "trusted: false", "trusted: true", 1))
	if got := textOf(callAs(t, agent, "1", "good chat", "test_writeslow", "x")); got != "done" {
		t.Errorf("got %q", got)
	}
	f.stop() // It is remembered after a restart.
	f.start()
	agent = f.agent("jarvis")
	result := make(chan string, 1)
	go func() { result <- textOf(callAs(t, agent, "2", "bad chat", "test_writeslow", "x")) }()
	f.eventually(func() bool { return len(f.waiting(owner)) == 1 })
	approval := f.waiting(owner)[0]
	if !strings.Contains(approval.Text, "Reason: this chat read text that somebody else wrote") || f.ran() != 1 {
		t.Errorf("got %q", approval.Text)
	}
	f.send(owner, "POST", "/approvals/"+approval.ID, Answer{Answer: "no"})
	if got := <-result; !strings.Contains(got, "said no") {
		t.Errorf("got %q", got)
	}
}
