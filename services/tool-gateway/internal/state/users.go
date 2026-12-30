package state

import (
	"errors"
	"slices"
	"time"
)

const (
	chatsFile       = "chats.json"       // Which user each chat belongs to. Written by the gateway.
	preferencesFile = "preferences.json" // What each user approved in advance. Written by the gateway.
)

// ErrNotRemembered means that there is nothing to forget.
var ErrNotRemembered = errors.New("the user does not always approve this tool")

// Preferences are what one user approved in advance, for all of their chats.
type Preferences struct {
	Auto      bool      `json:"auto"` // Approve everything that would ask.
	AutoUntil time.Time `json:"auto_until,omitzero"`
	Always    []Always  `json:"always,omitempty"`
}

// Always is a tool that a user approved once and for all, as it was at that moment.
type Always struct {
	Agent       string    `json:"agent"`
	Tool        string    `json:"tool"`
	Fingerprint string    `json:"fingerprint"`
	Since       time.Time `json:"since"`
}

// AutoOn says whether auto mode is on and its time is not over.
func (p Preferences) AutoOn(now time.Time) bool {
	return p.Auto && (p.AutoUntil.IsZero() || now.Before(p.AutoUntil))
}

// Allows says whether these preferences answer for the user, and why.
func (p Preferences) Allows(agent, tool, fingerprint string, now time.Time) (reason string, ok bool) {
	for _, always := range p.Always {
		if always.Agent == agent && always.Tool == tool && always.Fingerprint == fingerprint {
			return "the user always approves this tool", true
		}
	}
	if p.AutoOn(now) {
		return "auto mode is on", true
	}
	return "", false
}

// ClaimChat gives a chat to a user. It returns the user that the chat belongs to, which is another
// one if they were first.
func (f *Folder) ClaimChat(agent, chat, user string) (owner string, err error) {
	if owner, err = f.ChatUser(agent, chat); err != nil || owner != "" {
		return owner, err
	}
	err = change(f, chatsFile, func(chats map[string]string) error {
		if chats[agent+"/"+chat] == "" {
			chats[agent+"/"+chat] = user
		}
		owner = chats[agent+"/"+chat]
		return nil
	})
	return owner, err
}

// ChatUser returns the user that a chat belongs to, or nothing.
func (f *Folder) ChatUser(agent, chat string) (string, error) {
	chats, err := read[map[string]string](f, chatsFile)
	return chats[agent+"/"+chat], err
}

// Preferences returns what a user approved in advance.
func (f *Folder) Preferences(user string) (Preferences, error) {
	all, err := read[map[string]Preferences](f, preferencesFile)
	return all[user], err
}

// SetAuto turns auto mode on or off for a user. A zero time means that it stays on.
func (f *Folder) SetAuto(user string, on bool, until time.Time) error {
	return f.changePreferences(user, func(p *Preferences) error {
		p.Auto, p.AutoUntil = on, until
		return nil
	})
}

// AlwaysApprove remembers a tool for a user. It replaces an older version of the same tool.
func (f *Folder) AlwaysApprove(user string, tool Always) error {
	return f.changePreferences(user, func(p *Preferences) error {
		p.Always = append(slices.DeleteFunc(p.Always, tool.same), tool)
		return nil
	})
}

// Forget removes what AlwaysApprove remembered.
func (f *Folder) Forget(user, agent, tool string) error {
	return f.changePreferences(user, func(p *Preferences) error {
		before := len(p.Always)
		p.Always = slices.DeleteFunc(p.Always, Always{Agent: agent, Tool: tool}.same)
		if len(p.Always) == before {
			return ErrNotRemembered
		}
		return nil
	})
}

func (a Always) same(other Always) bool { return a.Agent == other.Agent && a.Tool == other.Tool }

func (f *Folder) changePreferences(user string, edit func(*Preferences) error) error {
	return change(f, preferencesFile, func(all map[string]Preferences) error {
		p := all[user]
		p.Always = slices.Clone(p.Always)
		if err := edit(&p); err != nil {
			return err
		}
		all[user] = p
		return nil
	})
}
