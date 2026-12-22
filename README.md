# oms-provider-anthropic

Anthropic Messages API provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It streams Claude responses with tool calls, extended thinking and prompt caching.

## Use

```bash
oms-next module enable anthropic --apply
```

`claude` also works as the module name. Select it with `--provider anthropic`. The default model is `claude-sonnet-4-6`.

Set an API key or an OAuth token. If both are set, the API key is used.

| Variable | Purpose |
| --- | --- |
| `ANTHROPIC_API_KEY` | API key |
| `ANTHROPIC_OAUTH_TOKEN` | OAuth bearer token |
| `ANTHROPIC_BASE_URL` | Optional. Replaces `https://api.anthropic.com` |

Signed thinking is sent back only to the same endpoint, account and model family. After a switch to another model, older thinking is left out. The same holds when the system prompt, the tools or an earlier message changed, because Claude rejects thinking that was made with other content.

`--effort` sets adaptive thinking on Claude 4.6 and later, and a thinking budget on older models.

Tool calls from a provider without call IDs, such as Ollama, are replayed with an ID that OMS derives for the request (`oms_call_<number>`). A new reply with a missing or duplicate ID is still rejected.

## Permissions

- Network: `https://api.anthropic.com`
- Secret: `anthropic-api-key`, for `https://api.anthropic.com`

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
