# MCP server (bonus)

This exposes the same document classifier as Model Context Protocol tools, so an agent or an
IDE assistant can call it directly instead of going through the REST API. It is an optional,
isolated surface: it reuses `Backend.predict`, runs independently of the API, and has no
effect on the core service if removed. Rationale in
[../decisions/ADR-005-mcp-bonus-track.md](../decisions/ADR-005-mcp-bonus-track.md).

## Tools

| Tool | Input | Returns |
|---|---|---|
| `classify_document` | `document_text` | label, confidence, `is_ood`, model version |
| `explain_classification` | `document_text`, `top_k` | top-k class probabilities and the OOD signals (max probability, margin, entropy) |
| `list_categories` | none | the ten categories and the `other` label |

## Run it

```bash
pip install -e '.[mcp]'     # installs the MCP SDK
make train                  # ensure artifacts/model.joblib exists
python mcp/server.py        # serves over stdio
```

## Wire it into a client

For Claude Desktop or Cursor, add a stdio server entry pointing at this script. Example
configuration fragment:

```json
{
  "mcpServers": {
    "document-classification-service": {
      "command": "python",
      "args": ["mcp/server.py"],
      "cwd": "/absolute/path/to/this/repo",
      "env": { "CLASSIFIER_MODEL_PATH": "artifacts/model.joblib" }
    }
  }
}
```

Once connected, the client lists three tools and an agent can call `classify_document` as a
step in a larger workflow, for example triaging an inbox of documents before deeper review.

## Note on transport

The server uses stdio because it is the simplest transport to demonstrate locally and to
embed in a desktop client, with no ports or TLS to manage. A production deployment serving
remote agents would more likely use the streamable HTTP transport; that is a transport
swap, not a change to the tools.
