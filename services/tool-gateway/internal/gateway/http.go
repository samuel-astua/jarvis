package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"slices"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/requests"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/state"
)

// Approval is what the user sees of a request.
type Approval struct {
	ID     string          `json:"id"`
	Status requests.Status `json:"status"`
	Text   string          `json:"text"` // Everything that matters, ready to show.
}

// Answer is what the user says about a request.
type Answer struct {
	Answer string `json:"answer"` // Only yes, y or always approves. Other text is passed on to the model.
	Via    string `json:"via"`    // Where the user answered, for the log.
}

type nameKey struct{}

// Handler answers agents and users over HTTP. Each has its own key and its own addresses.
func (g *Gateway) Handler() http.Handler {
	agents := mcp.NewStreamableHTTPHandler(
		func(r *http.Request) *mcp.Server { return g.serverFor(name(r)) },
		// Each request stands alone, so one agent can never use the connection of another.
		&mcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true, Logger: g.log},
	)
	mux := http.NewServeMux()
	mux.Handle("/mcp", g.only(agent, agents.ServeHTTP))
	mux.Handle("DELETE /requests/{id}", g.only(agent, g.withdraw))
	mux.Handle("GET /approvals", g.only(user, g.listApprovals))
	mux.Handle("GET /approvals/{id}", g.only(user, g.showApproval))
	mux.Handle("POST /approvals/{id}", g.only(user, g.answerApproval))
	mux.Handle("PUT /chats/{agent}/{chat}", g.only(user, g.claimChat))
	mux.Handle("GET /chats/{agent}/{chat}", g.only(user, g.showChat))
	mux.Handle("GET /preferences", g.only(user, g.showPreferences))
	mux.Handle("PUT /preferences/auto", g.only(user, g.setAuto))
	mux.Handle("DELETE /preferences/always/{agent}/{tool}", g.only(user, g.forget))
	return http.NewCrossOriginProtection().Handler(mux)
}

type role bool

const (
	agent role = false
	user  role = true
)

// name returns whose key a request has.
func name(r *http.Request) string { return r.Context().Value(nameKey{}).(string) }

func (g *Gateway) only(who role, next http.HandlerFunc) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
		name, known := g.state.KeyName(key)
		if !ok || !known {
			http.Error(w, "a valid key is needed", http.StatusUnauthorized)
			return
		}
		if role(slices.Contains(g.users, name)) != who {
			http.Error(w, "this key cannot be used here", http.StatusForbidden)
			return
		}
		next.ServeHTTP(w, r.WithContext(context.WithValue(r.Context(), nameKey{}, name)))
	})
}

func (g *Gateway) withdraw(w http.ResponseWriter, r *http.Request) {
	if err := g.requests.Withdraw(name(r), r.PathValue("id")); err != nil {
		g.log.Error("cannot save a request", "error", err)
		http.Error(w, "the gateway cannot save this", http.StatusInternalServerError)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func show(r requests.Request) Approval {
	return Approval{ID: r.Approval, Status: r.Status, Text: Visible(r.Text())}
}

func (g *Gateway) listApprovals(w http.ResponseWriter, request *http.Request) {
	result := []Approval{}
	for _, r := range g.requests.Waiting() {
		if g.userOf(r) == name(request) {
			result = append(result, show(r))
		}
	}
	reply(w, http.StatusOK, result)
}

func (g *Gateway) showApproval(w http.ResponseWriter, r *http.Request) {
	request, err := g.find(r)
	if err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	reply(w, http.StatusOK, show(request))
}

// find returns the request in the address, if it belongs to the user.
func (g *Gateway) find(r *http.Request) (requests.Request, error) {
	request, err := g.requests.Find(r.PathValue("id"))
	if err == nil && g.userOf(request) != name(r) {
		return requests.Request{}, requests.ErrNoRequest
	}
	return request, err
}

func (g *Gateway) answerApproval(w http.ResponseWriter, r *http.Request) {
	var answer Answer
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10)).Decode(&answer); err != nil {
		http.Error(w, "the answer is not valid", http.StatusBadRequest)
		return
	}
	request, err := g.find(r)
	if err == nil {
		request, err = g.requests.Answer(request.Approval, answer.Answer)
	}
	switch {
	case errors.Is(err, requests.ErrNoRequest):
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	case errors.Is(err, requests.ErrTooLate):
		http.Error(w, err.Error(), http.StatusConflict)
		return
	case errors.Is(err, requests.ErrNoAnswer):
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	case err != nil:
		g.log.Error("cannot save an answer", "error", err)
		http.Error(w, "the gateway cannot save the answer", http.StatusInternalServerError)
		return
	}
	entry := newEntry(request, "answer")
	entry.Answer, entry.Via, entry.Detail = request.Answer, answer.Via, string(request.Status)
	if err := g.state.Log(entry); err != nil {
		g.log.Error("cannot write the log", "error", err)
	}
	if request.Answer == requests.Always {
		tool := state.Always{
			Agent: request.Agent, Tool: request.Tool, Fingerprint: request.Fingerprint, Since: entry.Time,
		}
		if err := g.state.AlwaysApprove(name(r), tool); err != nil {
			g.log.Error("cannot save the preferences", "error", err)
			http.Error(w, "this call is approved, but the gateway cannot remember it", http.StatusInternalServerError)
			return
		}
		g.approveWaiting(name(r))
	}
	reply(w, http.StatusOK, show(request))
}

func reply(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}
