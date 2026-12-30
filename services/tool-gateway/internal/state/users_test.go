package state

import (
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"
)

func TestPreferences(t *testing.T) {
	now := time.Now()
	always := []Always{{Agent: "jarvis", Tool: "notes_save", Fingerprint: "v1"}}
	for _, step := range []struct {
		name                     string
		preferences              Preferences
		agent, tool, fingerprint string
		want                     bool
	}{
		{"nothing", Preferences{}, "jarvis", "notes_save", "v1", false},
		{"always", Preferences{Always: always}, "jarvis", "notes_save", "v1", true},
		{"other agent", Preferences{Always: always}, "other", "notes_save", "v1", false},
		{"other tool", Preferences{Always: always}, "jarvis", "notes_delete", "v1", false},
		{"other version", Preferences{Always: always}, "jarvis", "notes_save", "v2", false},
		{"auto", Preferences{Auto: true}, "jarvis", "x", "v1", true},
		{"auto in time", Preferences{Auto: true, AutoUntil: now.Add(time.Second)}, "jarvis", "x", "v1", true},
		{"auto too late", Preferences{Auto: true, AutoUntil: now}, "jarvis", "x", "v1", false},
		{"off with a time", Preferences{AutoUntil: now.Add(time.Second)}, "jarvis", "x", "v1", false},
	} {
		if _, got := step.preferences.Allows(step.agent, step.tool, step.fingerprint, now); got != step.want {
			t.Errorf("%s: got %t", step.name, got)
		}
	}
}

func TestAutoModeKeepsTheOtherPreferences(t *testing.T) {
	folder := open(t)
	if err := folder.AlwaysApprove("owner", Always{Agent: "jarvis", Tool: "notes_save"}); err != nil {
		t.Fatal(err)
	}
	if err := folder.SetAuto("owner", true, time.Time{}); err != nil {
		t.Fatal(err)
	}
	if got, err := folder.Preferences("owner"); err != nil || !got.Auto || len(got.Always) != 1 {
		t.Errorf("got %v (%v)", got, err)
	}
	if got, err := folder.Preferences("guest"); err != nil || got.Auto || len(got.Always) != 0 {
		t.Errorf("another user has %v (%v)", got, err)
	}
}

func TestForgetIsForOneAgentAndTool(t *testing.T) {
	folder := open(t)
	kept := []Always{{Agent: "other", Tool: "notes_save"}, {Agent: "jarvis", Tool: "notes_delete"}}
	for _, tool := range append(kept, Always{Agent: "jarvis", Tool: "notes_save"}) {
		if err := folder.AlwaysApprove("owner", tool); err != nil {
			t.Fatal(err)
		}
	}
	if err := folder.Forget("owner", "jarvis", "notes_save"); err != nil {
		t.Fatal(err)
	}
	if got, err := folder.Preferences("owner"); err != nil || !slices.Equal(got.Always, kept) {
		t.Errorf("got %v (%v)", got, err)
	}
}

func TestOnlyOneUserGetsAChat(t *testing.T) {
	folder := open(t)
	for chat := range 20 {
		var claiming sync.WaitGroup
		owners := make([]string, 8)
		for i := range owners {
			claiming.Go(func() {
				var err error
				if owners[i], err = folder.ClaimChat("jarvis", fmt.Sprint(chat), fmt.Sprint("user", i)); err != nil {
					t.Error(err)
				}
			})
		}
		claiming.Wait()
		if len(slices.Compact(owners)) != 1 {
			t.Fatalf("several users think that the chat is theirs: %v", owners)
		}
	}
}
