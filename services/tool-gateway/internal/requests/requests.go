// Package requests remembers calls that need approval or change something, from the moment an agent
// asks until there is a result. A call that is repeated, for example after a crash, is recognized by
// its ID and never runs twice.
package requests

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

// How long an approval may take, and how long it stays valid.
const (
	AnswerWithin = 24 * time.Hour
	RunWithin    = 10 * time.Minute
)

// Status is where a request is. Only waiting, approved and running can still change.
type Status string

const (
	Waiting     Status = "waiting"     // For the owner.
	Approved    Status = "approved"    // The agent must now repeat the call.
	Running     Status = "running"     // The server has it.
	Finished    Status = "finished"    // There is a result.
	Rejected    Status = "rejected"    // The owner said no, or something else than yes.
	Withdrawn   Status = "withdrawn"   // The agent does not need it anymore.
	Expired     Status = "expired"     // Too late to answer or to run.
	Interrupted Status = "interrupted" // The gateway stopped while it was running.
)

// Request is one call. What was asked never changes.
type Request struct {
	Approval    string          `json:"approval"`       // Short, so that the owner can type it.
	User        string          `json:"user,omitempty"` // Who answers. The chat belongs to them.
	Agent       string          `json:"agent"`
	ID          string          `json:"id"` // Chosen by the agent, and the same if it repeats the call.
	Chat        string          `json:"chat"`
	Tool        string          `json:"tool"`
	Fingerprint string          `json:"fingerprint"` // Of the tool when the agent asked.
	Arguments   json.RawMessage `json:"arguments"`
	Reason      string          `json:"reason"`             // Why it needs approval.
	MustAsk     bool            `json:"must_ask,omitempty"` // Nothing that was approved in advance counts.
	Created     time.Time       `json:"created"`

	Status   Status          `json:"status"`
	Answered time.Time       `json:"answered,omitzero"`
	Answer   string          `json:"answer,omitempty"`
	Result   json.RawMessage `json:"result,omitempty"` // As text, so that nobody can change it.
}

// Text shows the owner exactly what would run.
func (r Request) Text() string {
	var text strings.Builder
	fmt.Fprintf(&text, "%s wants to run %s\n", r.Agent, r.Tool)
	var arguments map[string]json.RawMessage
	if err := json.Unmarshal(r.Arguments, &arguments); err != nil {
		fmt.Fprintf(&text, "  %s\n", r.Arguments)
	}
	for _, name := range slices.Sorted(maps.Keys(arguments)) {
		var value string
		shown := string(arguments[name])
		if json.Unmarshal(arguments[name], &value) == nil && strings.Contains(value, "\n") {
			// Every line is marked, so the text cannot look like part of the question.
			shown = "\n    | " + strings.ReplaceAll(value, "\n", "\n    | ")
		}
		fmt.Fprintf(&text, "  %q: %s\n", name, shown)
	}
	fmt.Fprintf(&text, "Reason: %s\n", r.Reason)
	return text.String()
}

// Normalize returns the arguments in one fixed form, so that what the owner sees is what runs. In
// JSON, a name can appear twice, and two programs may then read different values.
func Normalize(arguments json.RawMessage) (json.RawMessage, error) {
	if len(bytes.TrimSpace(arguments)) == 0 {
		return json.RawMessage("{}"), nil
	}
	decoder := json.NewDecoder(bytes.NewReader(arguments))
	decoder.UseNumber() // Large numbers must not change.
	var values map[string]any
	if err := decoder.Decode(&values); err != nil || values == nil {
		return nil, errors.New("the arguments must be a JSON object")
	}
	var result bytes.Buffer
	encoder := json.NewEncoder(&result)
	encoder.SetEscapeHTML(false)
	err := encoder.Encode(values)
	return bytes.TrimSpace(result.Bytes()), err
}

// Book holds all the requests, each in its own file. Only one program may use a folder.
type Book struct {
	folder string
	now    func() time.Time

	mu       sync.Mutex
	requests map[key]*Request
	changed  chan struct{} // Closed and replaced after every change.
}

type key struct{ agent, id string }

// Open reads the requests. The ones that were running have an unknown outcome.
func Open(folder string, now func() time.Time) (*Book, error) {
	if err := os.MkdirAll(folder, 0o700); err != nil {
		return nil, err
	}
	b := &Book{folder: folder, now: now, requests: map[key]*Request{}, changed: make(chan struct{})}
	files, err := filepath.Glob(filepath.Join(folder, "*.json"))
	if err != nil {
		return nil, err
	}
	for _, file := range files {
		content, err := os.ReadFile(file)
		if err != nil {
			return nil, err
		}
		r := &Request{}
		if err := json.Unmarshal(content, r); err != nil {
			return nil, fmt.Errorf("%s is damaged: %w", file, err)
		}
		if r.Arguments, err = Normalize(r.Arguments); err != nil { // The file has another layout.
			return nil, fmt.Errorf("%s is damaged: %w", file, err)
		}
		if r.Status == Running {
			r.Status = Interrupted
			if err := b.save(r); err != nil {
				return nil, err
			}
		}
		b.requests[key{r.Agent, r.ID}] = r
	}
	return b, nil
}

// Get returns the request that an agent made with an ID.
func (b *Book) Get(agent, id string) (Request, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	r, ok := b.requests[key{agent, id}]
	if !ok {
		return Request{}, false
	}
	b.expire(r)
	return *r, true
}

// Add saves a new request, or returns the one that already has this ID.
func (b *Book) Add(r Request) (saved Request, added bool, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if known, ok := b.requests[key{r.Agent, r.ID}]; ok {
		b.expire(known)
		return *known, false, nil
	}
	for r.Approval == "" || b.find(r.Approval) != nil {
		r.Approval = strings.ToLower(rand.Text()[:6])
	}
	r.Created = b.now().UTC()
	if err := b.save(&r); err != nil {
		return Request{}, false, err
	}
	b.requests[key{r.Agent, r.ID}] = &r
	b.announce()
	return r, true, nil
}

// Waiting returns the requests that need an answer, the oldest first.
func (b *Book) Waiting() []Request {
	b.mu.Lock()
	defer b.mu.Unlock()
	result := []Request{}
	for _, r := range b.requests {
		if b.expire(r); r.Status == Waiting {
			result = append(result, *r)
		}
	}
	slices.SortFunc(result, func(x, y Request) int { return x.Created.Compare(y.Created) })
	return result
}

// ErrNoRequest means that no approval has this ID.
var ErrNoRequest = errors.New("there is no such request")

// ErrTooLate means that the request does not wait for an answer.
var ErrTooLate = errors.New("this request is already")

// ErrNoAnswer means that the answer is empty.
var ErrNoAnswer = errors.New("answer yes, no, always or something else to tell the agent")

// Find returns a request by its approval ID.
func (b *Book) Find(approval string) (Request, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	r := b.find(approval)
	if r == nil {
		return Request{}, ErrNoRequest
	}
	b.expire(r)
	return *r, nil
}

// Always approves a call like "yes". The gateway also remembers it for later calls.
const Always = "always"

// Answer applies what the owner said. Only "yes", "y" and "always" approve. The first answer counts.
func (b *Book) Answer(approval, answer string) (Request, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	r := b.find(approval)
	if r == nil {
		return Request{}, ErrNoRequest
	}
	if b.expire(r); r.Status != Waiting {
		return *r, fmt.Errorf("%w %s", ErrTooLate, r.Status)
	}
	changed := *r
	changed.Answer, changed.Answered = strings.TrimSpace(answer), b.now().UTC()
	switch strings.ToLower(changed.Answer) {
	case "":
		return *r, ErrNoAnswer
	case "y", "yes":
		changed.Status = Approved
	case Always:
		changed.Status, changed.Answer = Approved, Always
	case "n", "no":
		changed.Status, changed.Answer = Rejected, "no"
	default:
		changed.Status = Rejected
	}
	return changed, b.update(r, changed)
}

// Start marks an approved request as running. Only one caller succeeds, so it can run only once.
func (b *Book) Start(agent, id string) (started bool, err error) {
	return b.move(agent, id, Running, nil, Approved)
}

// Finish saves the result.
func (b *Book) Finish(agent, id string, result any) error {
	content, err := json.Marshal(result)
	if err != nil {
		return err
	}
	_, err = b.move(agent, id, Finished, content, Approved, Running)
	return err
}

// Withdraw closes a request that has not started.
func (b *Book) Withdraw(agent, id string) error {
	_, err := b.move(agent, id, Withdrawn, nil, Waiting, Approved)
	return err
}

// Changed returns a channel that closes at the next change of any request.
func (b *Book) Changed() <-chan struct{} {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.changed
}

func (b *Book) move(agent, id string, to Status, result json.RawMessage, from ...Status) (bool, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	r, ok := b.requests[key{agent, id}]
	if !ok {
		return false, nil
	}
	if b.expire(r); !slices.Contains(from, r.Status) {
		return false, nil
	}
	changed := *r
	changed.Status, changed.Result = to, result
	err := b.update(r, changed)
	return err == nil, err
}

func (b *Book) find(approval string) *Request {
	for _, r := range b.requests {
		if r.Approval == approval {
			return r
		}
	}
	return nil
}

// expire does not save: the times are in the file, so the result is the same after a restart.
func (b *Book) expire(r *Request) {
	now := b.now()
	if (r.Status == Waiting && now.After(r.Created.Add(AnswerWithin))) ||
		(r.Status == Approved && now.After(r.Answered.Add(RunWithin))) {
		r.Status = Expired
	}
}

// update saves first, so what the book says is never ahead of the file.
func (b *Book) update(r *Request, changed Request) error {
	if err := b.save(&changed); err != nil {
		return err
	}
	*r = changed
	b.announce()
	return nil
}

func (b *Book) announce() {
	close(b.changed)
	b.changed = make(chan struct{})
}

func (b *Book) save(r *Request) error {
	content, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	file, err := os.CreateTemp(b.folder, "*.tmp") // Only the owner can read it.
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(file.Name()) }()
	_, err = file.Write(content)
	if err := errors.Join(err, file.Sync(), file.Close()); err != nil {
		return err
	}
	if err := os.Rename(file.Name(), filepath.Join(b.folder, r.Approval+".json")); err != nil {
		return err
	}
	folder, err := os.Open(b.folder) // Without this, a power cut could undo the change of name.
	if err != nil {
		return err
	}
	return errors.Join(folder.Sync(), folder.Close())
}
