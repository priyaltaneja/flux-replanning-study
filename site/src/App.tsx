import { useEffect, useState } from 'react';
import { Hero } from './sections/Hero';
import { PrimerIntro, P1, P2, P3, P4 } from './sections/PrimerA';
import { P5, P6, P7, P8 } from './sections/PrimerB';
import { Model, Claim, Assumption, Test } from './sections/PartsOneTwo';
import { Results, Verdict, Advice } from './sections/PartThree';
import { Limits, Footer } from './sections/Back';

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
      <select aria-label="Jump to chapter" value={current} onChange={event => { window.location.hash = event.target.value; }}>
        <option value="top">Overview</option>
        {chapters.map(({ id, label }) => <option key={id} value={id}>{label}</option>)}
      </select>
    </nav>
  );
}

export function App() {
  useEffect(() => {
    const hash = window.location.hash;
    const target = document.getElementById(hash.slice(1));
    if (!target) return;
    let active = true;
    document.fonts.ready.then(() => {
      if (active && window.location.hash === hash) target.scrollIntoView({ behavior: 'instant' });
    });
    return () => { active = false; };
  }, []);
  return (
    <>
      <header className="topbar">
        <div className="topbar-in">
          <a className="brand" href="#top" aria-label="Back to the introduction" title="Back to the introduction">
            <img src={new URL('./robot-arm.svg', import.meta.url).href} width="34" height="34" alt="" />
          </a>
          <ChapterNav />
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
          <Footer />
        </main>
      </div>
    </>
  );
}
