# Migros Parser

Turn Migros CSV exports into a categorized spending report.

## Setup

1. Clone or download this repository onto your machine.
2. Install dependencies: `npm install`.
3. Create a `.env` file with your OpenAI credentials, e.g.
   ```
   OPENAI_API_KEY=sk-...
   OPENAI_MODEL=gpt-4o-mini
   ```
4. Drop Migros CSV exports into the `data/` folder.
5. Generate the report: `node index.mjs`.

The script will categorize unseen products, cache them, and write `report.html` in the project root.
