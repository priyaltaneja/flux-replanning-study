# How often should a robot replan?

[Live site](https://flux.priyaltaneja.com/)

Vercel serves the study from the `plan-horizon` project. The original Cloudflare Worker redirects to the custom domain. The React app bundles both JSON files in `src/data/`, so you can build without Python.

Run from `site/` with npm and Node.js 22.12+ or 20.x starting at 20.19.

```sh
npm ci
npm run dev      # Start Vite
npm run build    # Type-check with TypeScript and build dist/
npm run preview  # Serve the production build locally
```

## Refresh the data

From `site/`, run `npm run data` with Python 3 to regenerate `src/data/site.json`. It reads `results.json` from `compare/`, `horizon/`, and `horizon-pi05/` under `../outputs/`, plus `horizon/labs.json`.

To refresh the frame 59 replay, use uv and `episode-000000.parquet` from both horizon directories.

```sh
uv run --locked --project .. python scripts/export_replay.py > src/data/replay.json.tmp &&
  mv src/data/replay.json.tmp src/data/replay.json
```
