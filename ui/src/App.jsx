// App shell: dark records-system header with tabs, hash routing between pages.
import { useEffect, useState } from "react";
import { Tooltip } from "./components/Tooltip.jsx";
import Home from "./pages/Home.jsx";
import Predict from "./pages/Predict.jsx";
import Generate from "./pages/Generate.jsx";
import HowItWorks from "./pages/HowItWorks.jsx";
import Fidelity from "./pages/Fidelity.jsx";
import Schedules from "./pages/Schedules.jsx";
import Privacy from "./pages/Privacy.jsx";
import Game from "./pages/Game.jsx";

const PAGES = { overview: Home, predict: Predict, generate: Generate, lab: HowItWorks, fidelity: Fidelity, ablation: Schedules, privacy: Privacy, game: Game };
const TABS = [
  ["overview", "Home"], ["predict", "Predict"], ["generate", "Generate"], ["lab", "How it works"],
  ["fidelity", "Results", ["fidelity", "ablation", "privacy"]], ["game", "Real or fake?"],
];

function useHashRoute() {
  const read = () => { const h = window.location.hash.slice(1); return PAGES[h] ? h : "overview"; };
  const [view, setView] = useState(read);
  useEffect(() => {
    const on = () => { setView(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return view;
}

export default function App() {
  const view = useHashRoute();
  const Page = PAGES[view];
  return (
    <>
      <header className="bar">
        <div className="wrap">
          <div className="brand">TabDiff Patient Lab</div>
          <nav className="tabs" aria-label="Sections">
            {TABS.map(([id, text, group]) => (
              <a key={id} href={"#" + id} aria-current={(group ? group.includes(view) : id === view) ? "page" : undefined}>{text}</a>
            ))}
          </nav>
        </div>
      </header>
      <Tooltip />
      <main className="wrap">
        <Page key={view} />
      </main>
    </>
  );
}

export function SubNav({ view }) {
  return (
    <nav className="subnav" aria-label="Results">
      {[["fidelity", "Looks real?"], ["ablation", "Noise schedules"], ["privacy", "Privacy"]].map(([id, t]) => (
        <a key={id} href={"#" + id} aria-current={id === view ? "page" : undefined}>{t}</a>
      ))}
    </nav>
  );
}

/** Loading and error states for pages that wait on data. */
export function Loading({ error, what = "results" }) {
  return <p className="note">{error ? `Could not load the ${what}. Reload the page to try again.` : "Loading…"}</p>;
}
