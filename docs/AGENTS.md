# AGENTS.md

[README.md](README.md) says how to preview the site, what a page may use and how to add one. Past that:

- A page can render wrong while `npm run build` passes, so look at the pages you touched.
- A guide's frontmatter has a `title` and a one-sentence `description`; the body starts at `##`, since the title is the page's `#`.
- A new page also gets a card in the overview, `content/index.mdx`.
- The header and styles in `preview/` and the `astro` and `@astrojs/starlight` versions in `package.json` match ailoy.co's: change them there too.
- Code that differs by language goes in `<Tabs syncKey="lang">` with one `<TabItem label="...">` per language, labelled exactly `Python`, `Node.js` and `Rust` so a reader's choice carries across pages. A file name goes on the fence as `title="Cargo.toml"`.
- Notes are Starlight asides, `:::note`, `:::tip`, `:::caution` or `:::danger`, closed by `:::`. VitePress syntax (`::: code-group`, `:::warning`, a `[label]` after a fence) does not work here, and the build does not catch it.
- MDX reads `{`, `}` and `<` in prose as code: put them in backticks or escape them (`\{`, `&lt;`).
