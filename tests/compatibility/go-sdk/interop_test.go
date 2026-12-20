package gosdk_test

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
	aopt "github.com/anthropics/anthropic-sdk-go/option"
	"github.com/openai/openai-go"
	oopt "github.com/openai/openai-go/option"
	"github.com/openai/openai-go/responses"
	"github.com/openai/openai-go/shared"
)

func mustConfig(t *testing.T) (baseURL, apiKey, model string, httpClient *http.Client) {
	t.Helper()
	baseURL = strings.TrimRight(os.Getenv("LLMINFER_BASE_URL"), "/")
	apiKey = os.Getenv("LLMINFER_API_KEY")
	model = os.Getenv("LLMINFER_MODEL")
	if model == "" {
		model = "default"
	}
	if baseURL == "" || apiKey == "" {
		t.Skip("Set LLMINFER_BASE_URL and LLMINFER_API_KEY to run live Go SDK interop tests")
	}

	tlsCfg := &tls.Config{MinVersion: tls.VersionTLS12}
	if caPath := os.Getenv("LLMINFER_CACERT"); caPath != "" {
		pemBytes, err := os.ReadFile(caPath)
		if err != nil {
			t.Fatalf("failed reading LLMINFER_CACERT %s: %v", caPath, err)
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pemBytes) {
			t.Fatalf("failed parsing PEM certificate %s", caPath)
		}
		tlsCfg.RootCAs = pool
	}
	httpClient = &http.Client{
		Timeout:   120 * time.Second,
		Transport: &http.Transport{TLSClientConfig: tlsCfg},
	}
	return baseURL, apiKey, model, httpClient
}

func TestOpenAIGoSDKInterop(t *testing.T) {
	baseURL, apiKey, model, httpClient := mustConfig(t)
	ctx := context.Background()

	client := openai.NewClient(
		oopt.WithBaseURL(baseURL+"/v1/"),
		oopt.WithAPIKey(apiKey),
		oopt.WithHTTPClient(httpClient),
	)

	t.Run("ModelsList", func(t *testing.T) {
		page, err := client.Models.List(ctx)
		if err != nil {
			t.Fatalf("Models.List failed: %v", err)
		}
		if len(page.Data) == 0 {
			t.Fatalf("expected at least 1 loaded model from GET /v1/models")
		}
		t.Logf("Loaded model: %s", page.Data[0].ID)
	})

	t.Run("ChatCompletionsNonStreaming", func(t *testing.T) {
		resp, err := client.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
			Model:       openai.ChatModel(model),
			MaxTokens:   openai.Int(24),
			Temperature: openai.Float(0.0),
			Messages: []openai.ChatCompletionMessageParamUnion{
				openai.UserMessage("What is 2 + 2? Reply briefly."),
			},
		})
		if err != nil {
			t.Fatalf("Chat.Completions.New failed: %v", err)
		}
		if len(resp.Choices) == 0 || strings.TrimSpace(resp.Choices[0].Message.Content) == "" {
			t.Fatalf("expected non-empty completion text")
		}
		if resp.Usage.PromptTokens <= 0 || resp.Usage.CompletionTokens <= 0 {
			t.Fatalf("expected positive token usage, got %+v", resp.Usage)
		}
		t.Logf("Chat reply: %q (usage: %d+%d)", resp.Choices[0].Message.Content, resp.Usage.PromptTokens, resp.Usage.CompletionTokens)
	})

	t.Run("ChatCompletionsStreaming", func(t *testing.T) {
		stream := client.Chat.Completions.NewStreaming(ctx, openai.ChatCompletionNewParams{
			Model:       openai.ChatModel(model),
			MaxTokens:   openai.Int(20),
			Temperature: openai.Float(0.0),
			Messages: []openai.ChatCompletionMessageParamUnion{
				openai.UserMessage("Say OK."),
			},
			StreamOptions: openai.ChatCompletionStreamOptionsParam{
				IncludeUsage: openai.Bool(true),
			},
		})
		defer stream.Close()

		var sb strings.Builder
		chunks := 0
		for stream.Next() {
			ch := stream.Current()
			chunks++
			if len(ch.Choices) > 0 {
				sb.WriteString(ch.Choices[0].Delta.Content)
			}
		}
		if err := stream.Err(); err != nil {
			t.Fatalf("Chat.Completions streaming error: %v", err)
		}
		if chunks == 0 || strings.TrimSpace(sb.String()) == "" {
			t.Fatalf("expected streamed deltas, got chunks=%d text=%q", chunks, sb.String())
		}
		t.Logf("Streamed chat (%d chunks): %q", chunks, sb.String())
	})

	t.Run("ResponsesNonStreaming", func(t *testing.T) {
		resp, err := client.Responses.New(ctx, responses.ResponseNewParams{
			Model:           openai.ChatModel(model),
			Input:           responses.ResponseNewParamsInputUnion{OfString: openai.String("Say hello.")},
			MaxOutputTokens: openai.Int(20),
			Temperature:     openai.Float(0.0),
		})
		if err != nil {
			t.Fatalf("Responses.New failed: %v", err)
		}
		if strings.TrimSpace(resp.OutputText()) == "" {
			t.Fatalf("expected non-empty Responses output_text")
		}
		t.Logf("Responses reply: %q (status=%s)", resp.OutputText(), resp.Status)
	})

	t.Run("ResponsesStreaming", func(t *testing.T) {
		stream := client.Responses.NewStreaming(ctx, responses.ResponseNewParams{
			Model:           openai.ChatModel(model),
			Input:           responses.ResponseNewParamsInputUnion{OfString: openai.String("Say ok.")},
			MaxOutputTokens: openai.Int(16),
			Temperature:     openai.Float(0.0),
		})
		defer stream.Close()

		events := 0
		sawCompleted := false
		for stream.Next() {
			ev := stream.Current()
			events++
			if ev.Type == "response.completed" || ev.Type == "response.incomplete" {
				sawCompleted = true
			}
		}
		if err := stream.Err(); err != nil {
			t.Fatalf("Responses streaming error: %v", err)
		}
		if events == 0 || !sawCompleted {
			t.Fatalf("expected semantic Responses SSE events ending in completed/incomplete (events=%d)", events)
		}
	})

	t.Run("ChatCompletionsStructuredJsonSchema", func(t *testing.T) {
		schema := map[string]any{
			"type": "object",
			"properties": map[string]any{
				"city": map[string]any{"type": "string"},
				"ok":   map[string]any{"type": "boolean"},
			},
			"required":             []string{"city", "ok"},
			"additionalProperties": false,
		}
		resp, err := client.Chat.Completions.New(ctx, openai.ChatCompletionNewParams{
			Model:       openai.ChatModel(model),
			MaxTokens:   openai.Int(48),
			Temperature: openai.Float(0.0),
			Messages: []openai.ChatCompletionMessageParamUnion{
				openai.UserMessage("Return JSON with city=Prague and ok=true."),
			},
			ResponseFormat: openai.ChatCompletionNewParamsResponseFormatUnion{
				OfJSONSchema: &shared.ResponseFormatJSONSchemaParam{
					JSONSchema: shared.ResponseFormatJSONSchemaJSONSchemaParam{
						Name:   "city_status",
						Strict: openai.Bool(true),
						Schema: schema,
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("Chat.Completions structured json_schema failed: %v", err)
		}
		var parsed map[string]any
		if err := json.Unmarshal([]byte(resp.Choices[0].Message.Content), &parsed); err != nil {
			t.Fatalf("expected valid JSON object, got %q: %v", resp.Choices[0].Message.Content, err)
		}
		if _, ok := parsed["city"].(string); !ok {
			t.Fatalf("expected string 'city' in %v", parsed)
		}
		if _, ok := parsed["ok"].(bool); !ok {
			t.Fatalf("expected bool 'ok' in %v", parsed)
		}
	})

	t.Run("LegacyCompletionsStreaming", func(t *testing.T) {
		stream := client.Completions.NewStreaming(ctx, openai.CompletionNewParams{
			Model:       openai.CompletionNewParamsModel(model),
			Prompt:      openai.CompletionNewParamsPromptUnion{OfString: openai.String("1, 2, 3,")},
			MaxTokens:   openai.Int(8),
			Temperature: openai.Float(0.0),
		})
		defer stream.Close()

		var sb strings.Builder
		for stream.Next() {
			ch := stream.Current()
			if len(ch.Choices) > 0 {
				sb.WriteString(ch.Choices[0].Text)
			}
		}
		if err := stream.Err(); err != nil {
			t.Fatalf("Completions streaming error: %v", err)
		}
		if sb.Len() == 0 {
			t.Fatalf("expected non-empty legacy completion SSE output")
		}
	})
}

func TestAnthropicGoSDKInterop(t *testing.T) {
	baseURL, apiKey, model, httpClient := mustConfig(t)
	ctx := context.Background()

	client := anthropic.NewClient(
		aopt.WithBaseURL(baseURL),
		aopt.WithAPIKey(apiKey),
		aopt.WithHTTPClient(httpClient),
	)

	t.Run("MessagesCountTokens", func(t *testing.T) {
		cnt, err := client.Messages.CountTokens(ctx, anthropic.MessageCountTokensParams{
			Model: anthropic.Model(model),
			Messages: []anthropic.MessageParam{
				anthropic.NewUserMessage(anthropic.NewTextBlock("Count these tokens please.")),
			},
		})
		if err != nil {
			t.Fatalf("Messages.CountTokens failed: %v", err)
		}
		if cnt.InputTokens <= 0 {
			t.Fatalf("expected positive input_tokens, got %d", cnt.InputTokens)
		}
		t.Logf("Anthropic count_tokens: %d", cnt.InputTokens)
	})

	t.Run("MessagesNonStreaming", func(t *testing.T) {
		msg, err := client.Messages.New(ctx, anthropic.MessageNewParams{
			Model:       anthropic.Model(model),
			MaxTokens:   24,
			Temperature: anthropic.Float(0.0),
			System: []anthropic.TextBlockParam{
				{Text: "Be concise."},
			},
			Messages: []anthropic.MessageParam{
				anthropic.NewUserMessage(anthropic.NewTextBlock("What is 2 + 2?")),
			},
		})
		if err != nil {
			t.Fatalf("Messages.New failed: %v", err)
		}
		if len(msg.Content) == 0 || !strings.Contains(msg.Content[0].Text, "4") {
			t.Fatalf("expected Anthropic reply containing '4', got %+v", msg.Content)
		}
		t.Logf("Anthropic reply: %q (stop=%s)", msg.Content[0].Text, msg.StopReason)
	})

	t.Run("MessagesStreaming", func(t *testing.T) {
		stream := client.Messages.NewStreaming(ctx, anthropic.MessageNewParams{
			Model:       anthropic.Model(model),
			MaxTokens:   20,
			Temperature: anthropic.Float(0.0),
			Messages: []anthropic.MessageParam{
				anthropic.NewUserMessage(anthropic.NewTextBlock("Say OK.")),
			},
		})
		defer stream.Close()

		acc := anthropic.Message{}
		for stream.Next() {
			ev := stream.Current()
			if err := acc.Accumulate(ev); err != nil {
				t.Fatalf("Anthropic SSE accumulate error: %v", err)
			}
		}
		if err := stream.Err(); err != nil {
			t.Fatalf("Anthropic streaming error: %v", err)
		}
		if len(acc.Content) == 0 {
			t.Fatalf("expected accumulated Anthropic content blocks")
		}
		t.Logf("Anthropic streamed reply: %q", acc.Content[0].Text)
	})
}
