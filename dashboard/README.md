# React + Vite

This template provides a minimal setup to get React working in Vite with HMR and some Oxlint rules.

## Setup

The map runs on Mapbox GL JS and needs an access token to load anything.

1. Get a token from the [Mapbox account dashboard](https://account.mapbox.com/access-tokens/). In production, scope its URL restrictions to the domain(s) that will actually serve this app.
2. Copy `.env.example` to `.env` and set `VITE_MAPBOX_TOKEN`.
3. `npm install && npm run dev`.

`.env` is gitignored — never commit a real token. Deployment/CI needs `VITE_MAPBOX_TOKEN` injected as an environment variable at build time.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the Oxlint configuration

If you are developing a production application, we recommend using TypeScript with type-aware lint rules enabled. Check out the [TS template](https://github.com/vitejs/vite/tree/main/packages/create-vite/template-react-ts) for information on how to integrate TypeScript and Oxlint's TypeScript related rules in your project.
