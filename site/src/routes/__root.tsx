import { useReactive } from "@bgub/fig";
import { createRootRouteWithContext, HeadContent, Link, Outlet } from "@bgub/fig-tanstack-router";
import { StartScripts, type StartDataContext } from "@bgub/fig-tanstack-start";
import { inject } from "@vercel/analytics";
import { SiteFooter } from "../components/Sponsor";
import styles from "../styles.css?url";

export const Route = createRootRouteWithContext<StartDataContext>()({
  component: Document,
  head: () => ({ links: [{ rel: "stylesheet", href: styles, precedence: "app" }] }),
});

function Document() {
  useReactive((): undefined => {
    inject({ mode: import.meta.env.DEV ? "development" : "production" });
  }, []);

  return (
    <html lang="en">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <link
          rel="icon"
          href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath stroke='%23e64a20' stroke-width='4' stroke-linecap='round' d='M4 13v6M12 3v26M20 7v18M28 13v6'/%3E%3C/svg%3E"
        />
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Instrument+Serif&amp;family=Public+Sans:wght@400;500;600&amp;display=swap"
        />
        <HeadContent />
      </head>
      <body id="top">
        <header class="topbar">
          <div class="wrap">
            <Link class="brand" to="/">
              <svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
                <path
                  stroke="currentColor"
                  stroke-width="4"
                  stroke-linecap="round"
                  d="M4 13v6M12 3v26M20 7v18M28 13v6"
                />
              </svg>
              Pokka <span>1.1</span>
            </Link>
            <nav aria-label="Main">
              <Link to="/docs">Docs</Link>
              <Link to="/demo">Demo</Link>
              <Link to="/benchmarks">Benchmarks</Link>
              <a href="https://github.com/bgub/pokka">GitHub</a>
            </nav>
          </div>
        </header>
        <Outlet />
        <SiteFooter />
        <StartScripts />
      </body>
    </html>
  );
}
