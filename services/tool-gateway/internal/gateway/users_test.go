package gateway

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// want sends a request and checks the status.
func (f *fixture) want(status int, key, method, path string, body any) string {
	f.t.Helper()
	got, content := f.send(key, method, path, body)
	if got != status {
		f.t.Errorf("%s %s: got %d %s, want %d", method, path, got, content, status)
	}
	return content
}

func (f *fixture) claim(user, agent, chat string) {
	f.t.Helper()
	f.want(204, user, "PUT", "/chats/"+agent+"/"+chat, nil)
}

func (f *fixture) auto(user string, on bool) {
	f.t.Helper()
	f.want(200, user, "PUT", "/preferences/auto", Auto{On: on})
}

// writes makes a call that a rule says to ask about, and says whether it ran or waits.
func (f *fixture) writes(agent *mcp.ClientSession, chat, text string) bool {
	f.t.Helper()
	got, err := agent.CallTool(f.t.Context(), &mcp.CallToolParams{
		Name: "test_write", Arguments: map[string]any{"text": text}, Meta: mcp.Meta{metaRequestID: text, metaChatID: chat},
	})
	if err != nil {
		f.t.Fatal(err)
	}
	switch {
	case textOf(got) == "wrote "+text:
		return true
	case got.Meta[metaWaiting] != nil:
		return false
	}
	f.t.Fatalf("got %q", textOf(got))
	return false
}

func (f *fixture) runs(agent *mcp.ClientSession, chat, text string) {
	f.t.Helper()
	if !f.writes(agent, chat, text) {
		f.t.Errorf("%q in %q waits", text, chat)
	}
}

func (f *fixture) waits(agent *mcp.ClientSession, chat, text string) {
	f.t.Helper()
	if f.writes(agent, chat, text) {
		f.t.Errorf("%q in %q ran", text, chat)
	}
}

func (f *fixture) always(user, text string) {
	f.t.Helper()
	for _, approval := range f.waiting(user) {
		if strings.Contains(approval.Text, `"`+text+`"`) {
			f.want(200, user, "POST", "/approvals/"+approval.ID, Answer{Answer: " Always\n", Via: "terminal"})
			return
		}
	}
	f.t.Fatalf("%q does not wait", text)
}

// change makes the server offer another version of the tool, and the owner accepts it.
func (f *fixture) change(agent *mcp.ClientSession, description string) {
	f.t.Helper()
	f.write("description", description)
	f.eventually(func() bool {
		_, _ = agent.ListTools(f.t.Context(), nil)
		found, err := f.state.Found()
		return err == nil && found["test_write"].Definition.Description == description
	})
	f.accept("test_write")
}

func TestAlways(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner, guest := f.agent("jarvis"), f.key("owner"), f.key("guest")
	f.claim(owner, "jarvis", "one")
	f.claim(owner, "jarvis", "two")
	f.claim(guest, "jarvis", "theirs")
	f.waits(agent, "one", "milk")
	f.waits(agent, "two", "eggs") // Waits too, for the same tool.
	f.always(owner, "milk")
	f.runs(agent, "one", "milk")
	f.runs(agent, "two", "eggs")
	f.runs(agent, "one", "bread")
	f.waits(agent, "theirs", "their milk")
	f.waits(agent, "nobody's", "lost milk")

	f.stop()
	f.start()
	agent = f.agent("jarvis")
	f.runs(agent, "two", "after a restart")
	if log := f.read("state/calls.jsonl"); !strings.Contains(log, `"detail":"the user always approves this tool"`) ||
		!strings.Contains(log, `"user":"owner"`) || !strings.Contains(log, `"answer":"always"`) {
		t.Error("the log does not say why it ran")
	}

	f.change(agent, "Write somewhere else")
	f.waits(agent, "one", "changed tool")
	f.always(owner, "changed tool")
	f.runs(agent, "one", "changed tool")
	var now Preferences
	if err := json.Unmarshal([]byte(f.want(200, owner, "GET", "/preferences", nil)), &now); err != nil || len(now.Always) != 1 {
		t.Errorf("got %v (%v), want one version of the tool", now, err)
	}

	f.want(404, guest, "DELETE", "/preferences/always/jarvis/test_write", nil)
	f.want(200, owner, "DELETE", "/preferences/always/jarvis/test_write", nil)
	f.want(404, owner, "DELETE", "/preferences/always/jarvis/test_write", nil)
	f.waits(agent, "one", "forgotten")
}

func TestAlwaysIsForOneAgent(t *testing.T) {
	f := start(t)
	f.write("settings.yaml", strings.Replace(f.read("settings.yaml"), "test_write: allow", "test_write: ask", 1))
	f.accept("test_write")
	agent, other, owner := f.agent("jarvis"), f.agent("other"), f.key("owner")
	f.claim(owner, "jarvis", "one")
	f.claim(owner, "other", "one")
	f.waits(agent, "one", "milk")
	f.always(owner, "milk")
	f.runs(agent, "one", "milk")
	f.waits(other, "one", "milk")
}

func TestAutoMode(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner, guest := f.agent("jarvis"), f.key("owner"), f.key("guest")
	for _, chat := range []string{"one", "two"} {
		f.claim(owner, "jarvis", chat)
	}
	f.claim(guest, "jarvis", "theirs")
	f.waits(agent, "one", "milk")
	f.waits(agent, "theirs", "their milk")
	f.auto(owner, true)
	f.runs(agent, "one", "milk") // It waited already.
	f.runs(agent, "two", "eggs")
	f.waits(agent, "theirs", "their milk")
	f.waits(agent, "nobody's", "lost milk")
	f.stop()
	f.start()
	agent = f.agent("jarvis")
	f.runs(agent, "one", "after a restart")

	// What is blocked stays blocked.
	refused(t, agent, "test_echo", "not accepted")
	rules := f.read("settings.yaml")
	f.write("settings.yaml", strings.Replace(rules, "test_write: ask", "test_write: block", 1))
	refused(t, agent, "test_write", "blocked by a rule")
	f.write("settings.yaml", rules)
	f.write("description", "Write somewhere else")
	f.eventually(func() bool { return !strings.Contains(listed(t, agent), "test_write") })
	refused(t, agent, "test_write", "changed after")
	f.change(agent, "Write somewhere else")

	f.auto(owner, false)
	f.waits(agent, "one", "off again")
	log := f.read("state/calls.jsonl")
	for _, want := range []string{`"detail":"auto mode is on"`, `"via":"auto mode is on"`, `"event":"preference","detail":"auto mode on"`, `"detail":"auto mode off"`} {
		if !strings.Contains(log, want) {
			t.Errorf("the log has no %s", want)
		}
	}
}

func TestAutoModeWithATimeLimit(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	f.claim(owner, "jarvis", "one")
	for _, wrong := range []int64{-1, 366 * 24 * 3600, 1 << 62} {
		f.want(400, owner, "PUT", "/preferences/auto", Auto{On: true, ForSeconds: wrong})
	}
	f.waits(agent, "one", "still off")
	if shown := f.want(200, owner, "PUT", "/preferences/auto", Auto{On: true, ForSeconds: 2}); !strings.Contains(shown, "auto_until") {
		t.Errorf("got %s", shown)
	}
	f.runs(agent, "one", "in time")
	f.eventually(func() bool {
		return strings.Contains(f.want(200, owner, "GET", "/preferences", nil), `"auto":false`)
	})
	f.waits(agent, "one", "too late")
}

func TestNothingIsApprovedInAdvanceAfterUntrustedText(t *testing.T) {
	f := start(t)
	f.accept("test_write", "test_echo")
	agent, owner := f.agent("jarvis"), f.key("owner")
	f.claim(owner, "jarvis", "good")
	f.claim(owner, "jarvis", "bad")
	f.waits(agent, "good", "milk")
	f.always(owner, "milk")
	if err := f.state.MarkUntrusted("jarvis", "bad"); err != nil {
		t.Fatal(err)
	}
	f.waits(agent, "bad", "before auto mode")
	f.auto(owner, true)
	f.waits(agent, "bad", "before auto mode")
	f.waits(agent, "bad", "after auto mode")
	f.always(owner, "after auto mode") // Only this call.
	f.waits(agent, "bad", "another")
	f.runs(agent, "good", "eggs")
	if got := textOf(callAs(t, agent, "r", "bad", "test_echo", "reading is fine")); got != "reading is fine" {
		t.Errorf("got %q", got)
	}
}

func TestAChatBelongsToOneUser(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner, guest := f.agent("jarvis"), f.key("owner"), f.key("guest")
	f.claim(guest, "jarvis", "theirs")
	f.claim(guest, "jarvis", "theirs") // Again, as after a restart of the agent.
	f.want(409, owner, "PUT", "/chats/jarvis/theirs", nil)
	f.waits(agent, "theirs", "milk")
	if len(f.waiting(owner)) != 0 || len(f.waiting(guest)) != 1 {
		t.Fatal("the wrong user is asked")
	}
	path := "/approvals/" + f.waiting(guest)[0].ID
	f.want(404, owner, "GET", path, nil)
	f.want(404, owner, "POST", path, Answer{Answer: "yes"})
	f.waits(agent, "theirs", "milk")
	f.want(200, guest, "POST", path, Answer{Answer: "yes"})
	f.runs(agent, "theirs", "milk")

	f.waits(agent, "nobody's", "eggs") // An agent that says nothing about users.
	if len(f.waiting(owner)) != 1 || len(f.waiting(guest)) != 0 {
		t.Error("the first user is not asked")
	}
}

func TestAnAgentCannotChangePreferences(t *testing.T) {
	f := start(t)
	key := f.key("jarvis")
	f.want(403, key, "PUT", "/preferences/auto", Auto{On: true})
	f.want(403, key, "GET", "/preferences", nil)
	f.want(403, key, "DELETE", "/preferences/always/jarvis/test_write", nil)
	f.want(403, key, "PUT", "/chats/jarvis/one", nil)
	f.want(401, "x", "PUT", "/preferences/auto", Auto{On: true})
}

func TestProblemsWithFilesMeanAsking(t *testing.T) {
	f := start(t)
	f.accept("test_write")
	agent, owner := f.agent("jarvis"), f.key("owner")
	f.claim(owner, "jarvis", "one")
	f.auto(owner, true)
	f.write("state/preferences.json", "{")
	f.waits(agent, "one", "damaged")
	if err := os.Remove(filepath.Join(f.folder, "state/preferences.json")); err != nil {
		t.Fatal(err)
	}
	log := filepath.Join(f.folder, "state/calls.jsonl")
	if err := os.Rename(log, log+".old"); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(log, 0o700); err != nil {
		t.Fatal(err)
	}
	f.want(500, owner, "PUT", "/preferences/auto", Auto{On: true})
	if shown := f.want(200, owner, "GET", "/preferences", nil); !strings.Contains(shown, `"auto":false`) {
		t.Errorf("auto mode is on without a log: %s", shown)
	}
	f.auto(owner, false) // Turning it off always works.
}

func TestAUserCanAskIfTheirChatIsUntrusted(t *testing.T) {
	f := start(t)
	owner, guest := f.key("owner"), f.key("guest")
	f.claim(owner, "jarvis", "good")
	f.claim(owner, "jarvis", "bad")
	if err := f.state.MarkUntrusted("jarvis", "bad"); err != nil {
		t.Fatal(err)
	}

	if got := f.want(200, owner, "GET", "/chats/jarvis/good", nil); !strings.Contains(got, `"untrusted":false`) {
		t.Errorf("good chat: got %s", got)
	}
	if got := f.want(200, owner, "GET", "/chats/jarvis/bad", nil); !strings.Contains(got, `"untrusted":true`) {
		t.Errorf("bad chat: got %s", got)
	}
	f.want(404, guest, "GET", "/chats/jarvis/bad", nil)
	f.want(404, owner, "GET", "/chats/jarvis/unknown", nil)
	f.want(403, f.key("jarvis"), "GET", "/chats/jarvis/good", nil)
}
