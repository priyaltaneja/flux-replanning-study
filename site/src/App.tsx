import { useEffect, useState } from 'react';
import { Hero } from './sections/Hero';
import { PrimerIntro, P1, P2, P3, P4 } from './sections/PrimerA';
import { P5, P6, P7, P8 } from './sections/PrimerB';
import { Model, Claim, Assumption, Test } from './sections/PartsOneTwo';
import { Results, Verdict, Advice } from './sections/PartThree';
import { Limits, Footer } from './sections/Back';

const repository = 'https://github.com/priyaltaneja/flux-replanning-study';

function clearSectionHash() {
  const url = new URL(window.location.href);
  if (!document.getElementById(url.hash.slice(1))) return;
  url.hash = '';
  window.history.replaceState(window.history.state, '', url);
}

const chapters = [
  { id: 'part0', titleId: 'primer-title', label: 'Robotics 101', title: 'How a robot follows a plan',
    body: <><PrimerIntro /><P1 /><P2 /><P3 /><P4 /><P5 /><P6 /><P7 /><P8 /></> },
  { id: 'part1', label: 'BFL’s claim', title: 'How BFL compares the two models',
    body: <><Model /><Claim /><Assumption /></> },
  { id: 'test', alias: 'part2', titleId: 'replay-title', label: 'Testing', title: 'How I tested the plans', body: <Test /> },
  { id: 'results', alias: 'part3', label: 'Results', title: 'How accuracy changed as plans aged', body: <Results /> },
  { id: 'verdict', label: 'GPU costs', title: 'How much of the efficiency advantage remains', body: <Verdict /> },
  { id: 'advice', label: 'Deployment', title: 'How to run FLUX 3 Action', body: <Advice /> },
  { id: 'notes', alias: 'limits', label: 'Notes', title: 'What replay can’t tell us', body: <Limits /> },
];

function ChapterNav() {
  const [current, setCurrent] = useState('top');
  useEffect(() => {
    const sections = chapters.map(({ id }) => document.getElementById(id)!);
    const update = () => {
      const active = sections.filter(section => section.getBoundingClientRect().top <= 96).at(-1);
      setCurrent(active?.id ?? 'top');
    };
    update();
    window.addEventListener('scroll', update, { passive: true });
    window.addEventListener('resize', update);
    return () => {
      window.removeEventListener('scroll', update);
      window.removeEventListener('resize', update);
    };
  }, []);
  return (
    <nav className="chapters" aria-label="Chapters">
      {chapters.map(({ id, label }) => (
        <a key={id} href={`#${id}`} aria-current={current === id ? 'location' : undefined}>{label}</a>
      ))}
      <select aria-label="Jump to chapter" value={current} onChange={event => document.getElementById(event.target.value)?.scrollIntoView()}>
        <option value="top">Overview</option>
        {chapters.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
      </select>
    </nav>
  );
}

export function App() {
  useEffect(() => {
    window.addEventListener('hashchange', clearSectionHash);
    let active = true;
    document.fonts.ready.then(() => {
      if (!active || !window.location.hash) return;
      document.getElementById(window.location.hash.slice(1))?.scrollIntoView({ behavior: 'instant' });
      clearSectionHash();
    });
    return () => {
      active = false;
      window.removeEventListener('hashchange', clearSectionHash);
    };
  }, []);
  return (
    <>
      <header className="topbar">
        <div className="topbar-in">
          <button className="brand" type="button" onClick={() => window.scrollTo({ top: 0 })}
            aria-label="Back to the introduction" title="Back to the introduction">
            <img src={new URL('./robot-arm.svg', import.meta.url).href} width="34" height="34" alt="" />
          </button>
          <ChapterNav />
          <a className="github-link" href={repository} aria-label="View study source on GitHub" title="View study source on GitHub">
            <svg width="21" height="21" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
              <path d="M6.766 11.328c-2.063-.25-3.516-1.734-3.516-3.656 0-.781.281-1.625.75-2.188-.203-.515-.172-1.609.063-2.062.625-.078 1.468.25 1.968.703.594-.187 1.219-.281 1.985-.281.765 0 1.39.094 1.953.265.484-.437 1.344-.765 1.969-.687.218.422.25 1.515.046 2.047.5.593.766 1.39.766 2.203 0 1.922-1.453 3.375-3.547 3.64.531.344.89 1.094.89 1.954v1.625c0 .468.391.734.86.547C13.781 14.359 16 11.53 16 8.03 16 3.61 12.406 0 7.984 0 3.563 0 0 3.61 0 8.031a7.88 7.88 0 0 0 5.172 7.422c.422.156.828-.125.828-.547v-1.25c-.219.094-.5.156-.75.156-1.031 0-1.64-.562-2.078-1.609-.172-.422-.36-.672-.719-.719-.187-.015-.25-.093-.25-.187 0-.188.313-.328.625-.328.453 0 .844.281 1.25.86.313.452.64.655 1.031.655s.641-.14 1-.5c.266-.265.47-.5.657-.656" />
            </svg>
          </a>
        </div>
      </header>
      <div className="frame" id="top">
        <main>
          <Hero />
          {chapters.map(({ id, alias, titleId = `${id}-title`, label, title, body }) => (
            <section className="chapter" key={id} id={id} aria-labelledby={titleId}>
              <header id={alias}>
                <div className="eyebrow">{label}</div>
                <h2 id={titleId}>{title}</h2>
              </header>
              {body}
            </section>
          ))}
          <Footer repository={repository} />
        </main>
      </div>
    </>
  );
}
