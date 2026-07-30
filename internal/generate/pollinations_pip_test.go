package generate

import "testing"

func TestPollinationsPIPImageURL(t *testing.T) {
	seed := 42
	endpoint, width, height, err := pollinationsPIPImageURL(PollinationsPIPInput{
		Prompt: "a cat / robot", Width: 1280, Height: 768, Seed: &seed,
	})
	if err != nil {
		t.Fatal(err)
	}
	want := "https://image.pollinations.ai/prompt/a%20cat%20%2F%20robot?width=1280&height=768&seed=42&private=true"
	if endpoint != want || width != 1280 || height != 768 {
		t.Fatalf("endpoint=%q width=%d height=%d", endpoint, width, height)
	}
}
