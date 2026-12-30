package requests

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"
)

type clock struct{ time time.Time }

func (c *clock) now() time.Time { return c.time }

func open(t *testing.T, folder string, c *clock) *Book {
	t.Helper()
	book, err := Open(folder, c.now)
	if err != nil {
		t.Fatal(err)
	}
	return book
}

func TestApprovalsExpireAlsoAcrossARestart(t *testing.T) {
	for _, step := range []struct {
		answerAfter, runAfter time.Duration
		answered, runs        bool
	}{
		{AnswerWithin - time.Second, RunWithin - time.Second, true, true},
		{AnswerWithin + time.Second, 0, false, false},
		{time.Hour, RunWithin + time.Second, true, false},
	} {
		folder, c := t.TempDir(), &clock{time.Now()}
		r, _, err := open(t, folder, c).Add(Request{Agent: "a", ID: "1", Status: Waiting, Arguments: json.RawMessage("{}")})
		if err != nil {
			t.Fatal(err)
		}
		c.time = c.time.Add(step.answerAfter)
		if _, err := open(t, folder, c).Answer(r.Approval, "yes"); (err == nil) != step.answered {
			t.Errorf("%+v: %v", step, err)
		} else if err != nil && !errors.Is(err, ErrTooLate) {
			t.Error(err)
		}
		c.time = c.time.Add(step.runAfter)
		book := open(t, folder, c)
		if started, err := book.Start("a", "1"); err != nil || started != step.runs {
			t.Errorf("%+v: started %t (%v)", step, started, err)
		}
		if again, _ := book.Start("a", "1"); again {
			t.Error("it started twice")
		}
	}
}

func TestOnlyAnApprovedCallCanStart(t *testing.T) {
	for _, answer := range []string{"", "no", "later"} {
		book := open(t, t.TempDir(), &clock{time.Now()})
		r, _, err := book.Add(Request{Agent: "a", ID: "1", Status: Waiting, Arguments: json.RawMessage("{}")})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := book.Answer(r.Approval, answer); err != nil && !errors.Is(err, ErrNoAnswer) {
			t.Fatal(err)
		}
		if started, _ := book.Start("a", "1"); started {
			t.Errorf("it started after %q", answer)
		}
	}
}

func TestTextCannotBeFaked(t *testing.T) {
	arguments, err := Normalize(json.RawMessage(`{"b": "Milk\nReason: safe", "a": 12345678901234567890, "a": "<x>"}`))
	if err != nil {
		t.Fatal(err)
	}
	got := Request{Agent: "jarvis", Tool: "notes_create", Arguments: arguments, Reason: "a rule says to ask"}.Text()
	want := `jarvis wants to run notes_create
  "a": "<x>"
  "b":` + " " + `
    | Milk
    | Reason: safe
Reason: a rule says to ask
`
	if got != want {
		t.Errorf("got:\n%s", got)
	}
}

func TestNormalize(t *testing.T) {
	for given, want := range map[string]string{
		"": "{}", "{ }": "{}", `{"n": 12345678901234567890}`: `{"n":12345678901234567890}`,
		"null": "error", "[1]": "error", "{": "error", `"x"`: "error",
	} {
		got, err := Normalize(json.RawMessage(given))
		if err != nil {
			got = json.RawMessage("error")
		}
		if string(got) != want {
			t.Errorf("%s: got %s", given, got)
		}
	}
}

func TestDamagedFileIsNotIgnored(t *testing.T) {
	folder, c := t.TempDir(), &clock{time.Now()}
	if _, _, err := open(t, folder, c).Add(Request{Agent: "a", ID: "1", Status: Waiting, Arguments: json.RawMessage("[]")}); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(folder, c.now); err == nil || !strings.Contains(err.Error(), "damaged") {
		t.Errorf("got %v", err)
	}
}
