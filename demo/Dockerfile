FROM node:22-slim AS base
RUN corepack enable pnpm

WORKDIR /app

# Install deps
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

# Copy source + data
COPY . .

# Build
ENV USE_STORED_RESULTS=true
RUN pnpm build

# --- Production image ---
FROM node:22-slim AS runner
WORKDIR /app
ENV NODE_ENV=production
ENV USE_STORED_RESULTS=true
ENV PORT=3000

# Copy standalone server + static assets + public data
COPY --from=base /app/.next/standalone ./
COPY --from=base /app/.next/static ./.next/static
COPY --from=base /app/public ./public

EXPOSE 3000
CMD ["node", "server.js"]
