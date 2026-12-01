# Reference tool services

A self-contained FastAPI service that implements the HTTP endpoints the
CruxSearch agent calls for search, page reading, image retrieval, cropping and
image transfer. The original deployment wrapped **Serper (Google web / Images /
Lens)** and **Jina Reader** behind a private service; this reference
implementation follows the same design and adds keyless fallbacks so it runs
without accounts.

## Endpoints

| Endpoint | Request | Response |
|---|---|---|
| `POST /search` | `{query, num, use_cache}` | `{results: [{title, url, snippet, date?}]}` |
| `POST /fetch` | `{url, use_cache}` | `{content}` |
| `POST /fetch_and_summary` | `{url, goal, use_cache}` | `{summary}` |
| `POST /text_to_image_search` | `{query, num, use_cache}` | `{searched_results: [{title, url, imageUrl, thumbnailUrl, snippet}]}` |
| `POST /image_to_image_search` | `{image_url, use_cache}` | `{searched_results: [...]}` |
| `POST /image_crop` | `{image_url, bbox: [ymin, xmin, ymax, xmax], label}` | `{image_url}` |
| `POST /upload` | multipart `file`, or JSON `{image_base64}` | `{image_url}` |
| `POST /download` | `{url, use_cache}` | `{base64_data, metadata: {format, width, height, ...}}` |

Aliases matching the original service names are also available:
`/text_search`, `/fetch_webpage`, `/image_search`, `/fetch_image`,
`/upload_image`.

`GET /healthz` reports which providers are active.

## Providers

| Capability | Primary | Fallback |
|---|---|---|
| Web search | Serper `/search` (Google) | Wikipedia search API |
| Text-to-image | Serper `/images` (Google Images) | Wikimedia Commons search |
| Image-to-image | Serper `/lens` (Google Lens) | – (returns empty without a key) |
| Page content | Jina Reader (`r.jina.ai`) | direct HTTP + BeautifulSoup extraction |
| Page summary | OpenAI-compatible chat endpoint | deterministic extractive summary |
| Crop / upload / download | local Pillow + disk storage | – |

The keyless fallbacks keep the pipeline runnable for development. They are not
equivalent to the paper's setup: benchmark numbers are only comparable when the
same upstream search providers are used.

## Credentials at a glance

| Capability | Environment variables | Key required? | Behaviour without a key |
|---|---|---|---|
| Web search (`/search`) | `SERPER_API_KEY` | **Yes** for Google results | falls back to the Wikipedia search API (very limited coverage) |
| Text-to-image (`/text_to_image_search`) | `SERPER_API_KEY` | **Yes** for Google Images | falls back to Wikimedia Commons search |
| Image-to-image (`/image_to_image_search`) | `SERPER_API_KEY` | **Yes** (Google Lens) | returns an empty result list |
| Page content (`/fetch`) | `JINA_API_KEY` (optional) | No | Jina Reader works without a key but is rate-limited; on failure the service extracts text from the raw HTML itself |
| Page summary (`/fetch_and_summary`) | `SUMMARY_API_KEY`, `SUMMARY_BASE_URL`, `SUMMARY_MODEL` | **Yes** for LLM summaries | returns a deterministic extractive summary instead |
| Crop / upload / download | – | No | fully local (Pillow + disk storage) |

Only two external accounts are strictly needed to reproduce a realistic run:
a **Serper** key (search, Google Images, Lens) and an **OpenAI-compatible
endpoint + key** for the summarizer (and for the agent itself).

## Run

```bash
cd services
pip install -r requirements.txt
cp .env.example .env      # fill in SERPER_API_KEY / JINA_API_KEY / summary endpoint
set -a; source .env; set +a
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Docker:

```bash
docker build -t cruxsearch-services .
docker run --rm -p 8080:8080 --env-file .env -v "$PWD/_storage:/data" cruxsearch-services
```

## Wiring the agent to the service

Point the agent's tool URLs at this service (paths may be adjusted freely; the
agent only needs the endpoint contract):

```bash
export WEB_SEARCH_URL=http://localhost:8080/search
export WEB_FETCH_URL=http://localhost:8080/fetch
export WEB_FETCH_AND_SUMMARY_URL=http://localhost:8080/fetch_and_summary
export TEXT_TO_IMAGE_SEARCH_URL=http://localhost:8080/text_to_image_search
export IMAGE_TO_IMAGE_SEARCH_URL=http://localhost:8080/image_to_image_search
export IMAGE_CROP_SEARCH_URL=http://localhost:8080/image_crop
export IMAGE_UPLOAD_URL=http://localhost:8080/upload
export IMAGE_DOWNLOAD_URL=http://localhost:8080/download
```

`PUBLIC_BASE_URL` must be reachable by the agent, because crop/upload responses
return absolute image URLs (`/files/...`) that the agent downloads and feeds back
to the model.

## Storage and caching

- Uploaded and cropped images live in `STORAGE_DIR/files` and are served at
  `/files/<name>`.
- Search, page and image results are cached in `STORAGE_DIR/cache`; clients can
  bypass the cache with `use_cache: false`. Set `CACHE_ENABLED=false` to disable
  caching entirely.