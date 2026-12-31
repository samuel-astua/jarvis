package gateway

import (
	"encoding/json"
	"errors"
	"net/http"
	"time"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/requests"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

// Preferences are what a user approved in advance, as the user sees it.
type Preferences struct {
	Auto      bool           `json:"auto"`
	AutoUntil time.Time      `json:"auto_until,omitzero"`
	Always    []state.Always `json:"always"`
}

// Auto turns auto mode on or off. Without a time, it stays on until the user turns it off.
type Auto struct {
	On         bool  `json:"on"`
	ForSeconds int64 `json:"for_seconds,omitempty"`
}

// approvedInAdvance says whether the user of a chat already gave the answer. Nobody answers for a
// chat that has no user, because then an agent could avoid the preferences of its own user.
func (g *Gateway) approvedInAdvance(agent, chat, tool, fingerprint string) (reason string, ok bool) {
	user, err := g.state.ChatUser(agent, chat)
	if err != nil {
		g.log.Error("cannot read the users of the chats", "error", err)
		return "", false
	}
	if user == "" {
		return "", false
	}
	preferences, err := g.state.Preferences(user)
	if err != nil {
		g.log.Error("cannot read the preferences, so the user is asked", "error", err)
		return "", false
	}
	return preferences.Allows(agent, tool, fingerprint, time.Now())
}

// userOf returns who answers a request. Without a user, it is the first one in the settings.
func (g *Gateway) userOf(r requests.Request) string {
	if r.User == "" {
		return g.users[0]
	}
	return r.User
}

// approveWaiting applies new preferences to the calls that already wait.
func (g *Gateway) approveWaiting(user string) {
	for _, r := range g.requests.Waiting() {
		if r.User != user || r.MustAsk {
			continue
		}
		reason, ok := g.approvedInAdvance(r.Agent, r.Chat, r.Tool, r.Fingerprint)
		if !ok {
			continue
		}
		if _, err := g.requests.Answer(r.Approval, "yes"); err != nil {
			if !errors.Is(err, requests.ErrTooLate) {
				g.log.Error("cannot save an answer", "error", err)
			}
			continue
		}
		entry := newEntry(r, "answer")
		entry.Answer, entry.Via = "yes", reason
		if err := g.state.Log(entry); err != nil {
			g.log.Error("cannot write the log", "error", err)
		}
	}
}

// claimChat tells the gateway which user an agent works for in a chat. The user's key proves it.
func (g *Gateway) claimChat(w http.ResponseWriter, r *http.Request) {
	owner, err := g.state.ClaimChat(r.PathValue("agent"), r.PathValue("chat"), name(r))
	if err != nil {
		g.cannotSave(w, err)
		return
	}
	if owner != name(r) {
		http.Error(w, "this chat belongs to another user", http.StatusConflict)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// Chat is what the gateway knows about a chat, for its own user.
type Chat struct {
	Untrusted bool `json:"untrusted"` // It read text that others can write.
}

func (g *Gateway) showChat(w http.ResponseWriter, r *http.Request) {
	agent, chat := r.PathValue("agent"), r.PathValue("chat")
	owner, err := g.state.ChatUser(agent, chat)
	if err == nil && owner != name(r) {
		http.Error(w, "you have no such chat", http.StatusNotFound)
		return
	}
	untrusted, err2 := g.state.IsUntrusted(agent, chat)
	if err := errors.Join(err, err2); err != nil {
		g.log.Error("cannot read what is known about a chat", "error", err)
		http.Error(w, "the gateway cannot read the chat", http.StatusInternalServerError)
		return
	}
	reply(w, http.StatusOK, Chat{Untrusted: untrusted})
}

func (g *Gateway) showPreferences(w http.ResponseWriter, r *http.Request) {
	saved, err := g.state.Preferences(name(r))
	if err != nil {
		g.log.Error("cannot read the preferences", "error", err)
		http.Error(w, "the gateway cannot read the preferences", http.StatusInternalServerError)
		return
	}
	shown := Preferences{Auto: saved.AutoOn(time.Now()), Always: append([]state.Always{}, saved.Always...)}
	if shown.Auto {
		shown.AutoUntil = saved.AutoUntil
	}
	reply(w, http.StatusOK, shown)
}

func (g *Gateway) setAuto(w http.ResponseWriter, r *http.Request) {
	var auto Auto
	const longest = int64(365 * 24 * time.Hour / time.Second)
	err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10)).Decode(&auto)
	if err != nil || auto.ForSeconds < 0 || auto.ForSeconds > longest {
		http.Error(w, "this is not a valid setting for auto mode", http.StatusBadRequest)
		return
	}
	entry := state.Entry{Time: time.Now().UTC(), User: name(r), Event: "preference", Detail: "auto mode off"}
	var until time.Time
	if auto.On {
		entry.Detail = "auto mode on"
		if auto.ForSeconds > 0 {
			until = time.Now().Add(time.Duration(auto.ForSeconds) * time.Second).UTC()
			entry.Detail += " until " + until.Format(time.RFC3339)
		}
	}
	// Turning it on must be in the log. Turning it off must always work.
	if err := g.state.Log(entry); err != nil {
		g.log.Error("cannot write the log", "error", err)
		if auto.On {
			g.cannotSave(w, err)
			return
		}
	}
	if err := g.state.SetAuto(name(r), auto.On, until); err != nil {
		g.cannotSave(w, err)
		return
	}
	if auto.On {
		g.approveWaiting(name(r))
	}
	g.showPreferences(w, r)
}

func (g *Gateway) forget(w http.ResponseWriter, r *http.Request) {
	agent, tool := r.PathValue("agent"), r.PathValue("tool")
	if err := g.state.Forget(name(r), agent, tool); errors.Is(err, state.ErrNotRemembered) {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	} else if err != nil {
		g.cannotSave(w, err)
		return
	}
	entry := state.Entry{
		Time: time.Now().UTC(), User: name(r), Agent: agent, Tool: tool, Event: "preference", Detail: "no longer always approved",
	}
	if err := g.state.Log(entry); err != nil {
		g.log.Error("cannot write the log", "error", err)
	}
	g.showPreferences(w, r)
}

func (g *Gateway) cannotSave(w http.ResponseWriter, err error) {
	g.log.Error("cannot save", "error", err)
	http.Error(w, "the gateway cannot save this", http.StatusInternalServerError)
}
