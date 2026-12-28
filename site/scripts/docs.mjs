// Renders the Markdown in ../docs for the site, and publishes the raw files for agents.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import MarkdownIt from "markdown-it";
import highlight from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import python from "highlight.js/lib/languages/python";
import Slugger from "github-slugger";

const site = fileURLToPath(new URL("../", import.meta.url));
const repo = join(site, "..");
const ORIGIN = "https://pokka.bgub.dev";
const GITHUB = "https://github.com/bgub/pokka/blob/main/";

highlight.registerLanguage("bash", bash);
highlight.registerLanguage("python", python);

// The first page is served at /docs, the others at /docs/<slug>.
const PAGES = [
  {
    file: "getting-started",
    slug: "",
    group: "Use Pokka",
    nav: "Get started",
    summary: "Install Pokka, make your first clip and choose between Pokka and Pokka Mini.",
  },
  {
    file: "python",
    group: "Use Pokka",
    nav: "Python",
    summary: "Load a model, generate and stream audio, and clone voices from Python.",
  },
  {
    file: "cli",
    group: "Use Pokka",
    nav: "Command line",
    summary: "Turn text into audio files with the pokka command, with every option explained.",
  },
  {
    file: "voices",
    group: "Use Pokka",
    nav: "Voices and cloning",
    summary: "Listen to all 40 built-in voices, and clone your own from a 5–10 second recording.",
  },
  {
    file: "languages",
    group: "Use Pokka",
    nav: "Languages",
    summary: "Codes for all 25 languages, accents and dialects, and language detection.",
  },
  {
    file: "architecture",
    group: "Under the hood",
    nav: "Architecture",
    summary: "How the models, vocoder, runtime and text processing are built.",
  },
  {
    file: "training",
    group: "Under the hood",
    nav: "Training",
    summary: "Set up the training code, train or fine-tune Pokka, and export model bundles.",
  },
].map((page) => {
  const slug = page.slug ?? page.file;
  return {
    ...page,
    slug,
    source: join(repo, "docs", page.file + ".md"),
    path: slug ? "/docs/" + slug : "/docs",
  };
});

export const inputs = PAGES.map((page) => page.source);
export const paths = PAGES.map((page) => page.path);

const samples = JSON.parse(readFileSync(join(site, "src/voice-samples.json"), "utf8"));
const LABELS = { bash: "Terminal", python: "Python" };
const md = new MarkdownIt({ typographer: true });
const { escapeHtml } = md.utils;

md.renderer.rules.fence = (tokens, i) => {
  const { content, info } = tokens[i];
  const lang = info.trim();
  const code = highlight.getLanguage(lang)
    ? highlight.highlight(content, { language: lang }).value
    : escapeHtml(content);
  return (
    `<div class="code"><div class="split"><span>${escapeHtml(LABELS[lang] ?? lang)}</span>` +
    `<button type="button" data-copy>Copy</button></div>` +
    `<pre tabindex="0"><code>${code.trimEnd()}</code></pre></div>`
  );
};
// Option tables stack on phones, so the descriptions stay on screen.
md.renderer.rules.table_open = (tokens, i) => {
  const first = tokens.slice(i).find((token) => token.type === "inline").content;
  const kind = first === "Argument" || first === "Option" ? "table options" : "table";
  return `<div class="${kind}" tabindex="0"><table>`;
};
md.renderer.rules.table_close = () => "</table></div>";

function save(path, text) {
  mkdirSync(dirname(path), { recursive: true });
  if (!existsSync(path) || readFileSync(path, "utf8") !== text) writeFileSync(path, text);
}

/** Point a repository link at the site when the page is published there, otherwise at GitHub. */
function resolveLink(href, page, links) {
  if (href.startsWith(ORIGIN + "/")) return { web: href.slice(ORIGIN.length), raw: href };
  if (/^[a-z]+:/.test(href)) return { web: href, raw: href };
  const [file, hash] = href.split("#");
  const target = file ? join(dirname(page.source), file) : page.source;
  const suffix = hash ? "#" + hash : "";
  const found = PAGES.find((other) => other.source === target);
  if (found) {
    links.push({ from: page.file, to: found.file, hash });
    if (!file) return { web: suffix, raw: suffix };
    return { web: found.path + suffix, raw: ORIGIN + found.path + ".md" + suffix };
  }
  if (!existsSync(target)) throw new Error(`Broken link in docs/${page.file}.md: ${href}`);
  const url = GITHUB + relative(repo, target) + suffix;
  return { web: url, raw: url };
}

/** Add a play button before each voice ID that starts a table row. */
function addPlayButtons(html) {
  let count = 0;
  const out = html.replace(/<tr>\n<td><code>([\w-]+)<\/code>/g, (row, id) => {
    const src = samples[id];
    if (!src) throw new Error("No sample for voice " + id);
    count++;
    return (
      `<tr>\n<td class="voice"><button type="button" class="play-btn" data-play="/${src}" aria-label="Play ${id}">` +
      `<svg viewBox="0 0 20 20" aria-hidden="true"><path class="play" d="M6 3.5v13l11-6.5z"/>` +
      `<path class="pause" d="M5 4h3.5v12H5zM11.5 4H15v12h-3.5z"/></svg></button><code>${id}</code>`
    );
  });
  const expected = Object.keys(samples).length;
  if (count !== expected) throw new Error(`Voices page lists ${count} voices, expected ${expected}`);
  return out;
}

export function generate() {
  const links = [];
  const index = PAGES.map((page) => {
    let raw = readFileSync(page.source, "utf8");
    const title = raw.match(/^# (.+)\n/)[1];
    const tokens = md.parse(raw.slice(raw.indexOf("\n")), {});
    const slugger = new Slugger();
    const headings = [];
    tokens.forEach((token, i) => {
      if (token.type === "heading_open") {
        const text = tokens[i + 1].children.map((child) => child.content).join("");
        const id = slugger.slug(text);
        token.attrSet("id", id);
        headings.push({ id, text, level: Number(token.tag[1]) });
      }
      for (const child of token.children ?? []) {
        if (child.type !== "link_open") continue;
        const href = child.attrGet("href");
        const link = resolveLink(href, page, links);
        child.attrSet("href", link.web);
        raw = raw.replaceAll(`](${href})`, `](${link.raw})`);
      }
    });
    let html = md.renderer.render(tokens, md.options, {});
    if (page.file === "voices") html = addPlayButtons(html);
    save(join(site, "src/generated/docs", page.file + ".json"), JSON.stringify(html));
    save(join(site, "public" + page.path + ".md"), raw);
    const { file, slug, group, nav, summary, path } = page;
    return { file, slug, group, nav, summary, path, title, headings, raw };
  });

  for (const { from, to, hash } of links) {
    const target = index.find((page) => page.file === to);
    if (hash && !target.headings.some((heading) => heading.id === hash))
      throw new Error(`docs/${from}.md links to a missing heading: ${to}.md#${hash}`);
  }

  const pages = index.map(({ raw, ...page }) => page);
  save(join(site, "src/generated/pages.json"), JSON.stringify(pages));
  save(
    join(site, "public/llms.txt"),
    [
      "# Pokka",
      "",
      "> On-device text to speech in 25 languages, with streaming and voice cloning. Install with `pip install pokka-tts`.",
      "",
      ...pages.map((page) => `- [${page.title}](${ORIGIN}${page.path}.md): ${page.summary}`),
      `- [Benchmarks](${GITHUB}docs/benchmarks.md): Accuracy, voice match and speed against other local models.`,
      `- [Everything in one file](${ORIGIN}/llms-full.txt)`,
      "- [Source code](https://github.com/bgub/pokka)",
      "- [Model weights](https://huggingface.co/bgub/pokka)",
      "",
    ].join("\n"),
  );
  save(
    join(site, "public/llms-full.txt"),
    index.map((page) => page.raw.trim()).join("\n\n---\n\n") + "\n",
  );
}

if (process.argv[1] === fileURLToPath(import.meta.url)) generate();
