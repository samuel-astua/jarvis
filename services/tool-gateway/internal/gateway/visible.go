package gateway

import (
	"fmt"
	"strings"
	"unicode"
)

// Visible replaces hidden characters. A model or a server could use them to hide text from the owner.
func Visible(text string) string {
	var result strings.Builder
	for _, r := range text {
		if r == '\n' || r == '\t' || unicode.IsGraphic(r) {
			result.WriteRune(r)
		} else {
			fmt.Fprintf(&result, "\\u%04x", r)
		}
	}
	return result.String()
}
