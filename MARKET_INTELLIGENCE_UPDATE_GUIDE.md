# India Market Intelligence – Monthly Refresh

The app reads `data/market_intelligence.json`. This file is separate from the TimesPro training dataset.

## Monthly AI research process

A monthly ChatGPT automation researches India market indicators for the program taxonomy and returns proposed JSON updates with source URLs, publication dates, forecast periods, indicator definitions, confidence and relevance. Review the evidence before replacing the JSON file and committing it to GitHub.

## Rules

- Prefer official sources, regulators, government publications, industry associations and established research firms.
- Record the exact metric: market CAGR, annual spending growth, hiring growth, skills demand, etc. Never relabel one as another.
- Do not use a broad adjacent-industry growth rate as if it were education enrolment growth. Mark it as a proxy and reduce relevance/confidence.
- If no credible category-specific rate is found, retain the broad higher-education fallback and flag the data gap.
- Keep source URL, source date, forecast period, country, metric definition and review date.
- Do not overwrite a newer source with an older or weaker one.
- Human review is required before publishing new rates into the live app.

## Automatic weight formula

`weight = round_to_nearest_5(5 + 25 * (0.45 * growth_score + 0.35 * relevance + 0.20 * confidence))`

Where `growth_score = clip(max(growth_pct, 0) / 30, 0, 1)`. The result is bounded from 5% to 30%. This is a configurable decision heuristic, not a statistically trained coefficient.

## Important deployment note

The monthly ChatGPT automation creates a research/update report. It does not have permission to commit directly to the user's GitHub repository. After reviewing the report, replace `data/market_intelligence.json` and push the change to GitHub.


## In-app refresh button

The Optimal Launch Metrics section includes **Reload India Market Intelligence**.

- Normal app runs read `data/market_intelligence.json` from the local repository folder. They do not make an AI/web request.
- Clicking the button calls the OpenAI Responses API with web search enabled and asks for refreshed India-specific profiles for every category and vertical present in the consolidated program data.
- The returned JSON is validated for required fields, HTTPS source URLs, numeric growth values (-20% to 100%), and relevance/confidence scores (0 to 1).
- The refresh is all-or-nothing for the requested taxonomy. If a profile is missing or invalid, the current cache remains unchanged.
- On success, the previous JSON is copied to `data/market_intelligence_backups/` and the new file replaces `data/market_intelligence.json` atomically.
- The app then reruns and reads the new local cache. No AI call is made during subsequent normal page loads.

### Required Streamlit configuration

The app reuses the existing OpenAI integration. Configure these values in Streamlit Cloud > App > Settings > Secrets:

```toml
OPENAI_API_KEY = "your-openai-api-key"
OPENAI_MODEL = "gpt-5.6"
```

`OPENAI_MODEL` is optional if the app already uses the default model. The configured model must support the Responses API and web search preview tool.

### Persistence note

The cache and backups are written to the app's local `data/` directory. They survive Streamlit reruns, but a new deployment/rebuild may restore the JSON version committed to GitHub. To make a refreshed cache durable across deployments and available to all app instances, review the generated JSON and commit it to the repository (or later connect a persistent object store / approved Git provider integration).

The monthly ChatGPT research automation remains a separate research-report workflow. The in-app button is the on-demand mechanism that fetches and installs the refreshed cache into the running app.
