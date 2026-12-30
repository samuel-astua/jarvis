package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/requests"
	"github.com/samuel-astua/jarvis/services/tool-gateway/internal/settings"
)

// Approval is what the owner sees of a request.
type Approval struct {
	ID     string          `json:"id"`
	Status requests.Status `json:"status"`
	Text   string          `json:"text"` // Everything that matters, ready to show.
}

// Answer is what the owner says about a request.
type Answer struct {
	Answer string `json:"answer"` // Only yes or y approves. Other text is passed on to the model.
	Via    string `json:"via"`    // Where the owner answered, for the log.
}

type nameKey struct{}

// Handler answers agents and the owner over HTTP. Each has its own key and its own addresses.
func (g *Gateway) Handler() http.Handler {
	agents := mcp.NewStreamableHTTPHandler(
		func(r *http.Request) *mcp.Server { return g.serverFor(name(r)) },
		// Each request stands alone, so one agent can never use the connection of another.
		&mcp.StreamableHTTPOptions{Stateless: true, JSONResponse: true, Logger: g.log},
	)
	mux := http.NewServeMux()
	mux.Handle("/mcp", g.only(agent, agents))
	mux.Handle("DELETE /requests/{id}", g.only(agent, http.HandlerFunc(g.withdraw)))
	mux.Handle("GET /approvals", g.only(owner, http.HandlerFunc(g.listApprovals)))
	mux.Handle("GET /approvals/{id}", g.only(owner, http.HandlerFunc(g.showApproval)))
	mux.Handle("POST /approvals/{id}", g.only(owner, http.HandlerFunc(g.answerApproval)))
	return http.NewCrossOriginProtection().Handler(mux)
}

func agent(name string) bool { return name != settings.Owner }
func owner(name string) bool { return name == settings.Owner }

func name(r *http.Request) string { return r.Context().Value(nameKey{}).(string) }

func (g *Gateway) only(who func(name string) bool, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		key, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
		name, known := g.state.KeyName(key)
		if !ok || !known {
			http.Error(w, "a valid key is needed", http.StatusUnauthorized)
			return
		}
		if !who(name) {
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

func (g *Gateway) listApprovals(w http.ResponseWriter, _ *http.Request) {
	result := []Approval{}
	for _, r := range g.requests.Waiting() {
		result = append(result, show(r))
	}
	reply(w, http.StatusOK, result)
}

func (g *Gateway) showApproval(w http.ResponseWriter, r *http.Request) {
	request, err := g.requests.Find(r.PathValue("id"))
	if err != nil {
		http.Error(w, err.Error(), http.StatusNotFound)
		return
	}
	reply(w, http.StatusOK, show(request))
}

func (g *Gateway) answerApproval(w http.ResponseWriter, r *http.Request) {
	var answer Answer
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<10)).Decode(&answer); err != nil {
		http.Error(w, "the answer is not valid", http.StatusBadRequest)
		return
	}
	request, err := g.requests.Answer(r.PathValue("id"), answer.Answer)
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
	reply(w, http.StatusOK, show(request))
}

func reply(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}
