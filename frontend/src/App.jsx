import { useState, useEffect, useRef } from "react";
import VIDEO_DATA from './videos.json';

// This App was iteratively generated with the help of ChatGPT-5.2


const shuffleArray = (array) => {
  const shuffled = [...array];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
};

const renderMarkdown = (text) => {
  if (!text) return "";


  let html = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");


  html = html.replace(/\*\*(.*?)\*\*/g, "<strong class='font-bold text-base-content'>$1</strong>");


  html = html.replace(/\*(.*?)\*/g, "<em class='italic'>$1</em>");


  return html.split("\n").map((line, idx) => {
    const trimmed = line.trim();
    if (!trimmed) return null;


    if (trimmed.startsWith("-") || trimmed.startsWith("*")) {
      const content = trimmed.replace(/^[-*]\s*/, "");
      return (
        <div key={idx} className="flex gap-3 items-start mb-4 text-base-content/95 leading-relaxed text-sm md:text-base animate-in fade-in duration-300">
          <span className="text-primary font-black text-lg select-none">•</span>
          <span dangerouslySetInnerHTML={{ __html: content }} />
        </div>
      );
    }


    return (
      <p
        key={idx}
        className="mb-4 text-base-content/90 leading-relaxed text-sm md:text-base animate-in fade-in duration-300"
        dangerouslySetInnerHTML={{ __html: trimmed }}
      />
    );
  });
};


const TUTORIAL_VIDEO = {
  id: "tutorial",
  video_filename: "828.mp4",
  heatmap_url: "/heatmaps/heatmap_828_frame000000.jpg",
  explanations: {
    layperson: "- **Beobachtung (Cue):** Natural Skin texture\n- **Interpretation (Perception):** Das Modell fokussiert auf Stirn, Nase und Wangen, die realistische Hautstrukturen zeigen.\n\n- **Beobachtung (Cue):** Visible micro-imperfections\n- **Interpretation (Perception):** Die Aufmerksamkeit liegt auf Details der Haut, die natürliche Unebenheiten und individuelle Merkmale aufweisen.\n\n- **Fazit (Explanation):** Die unauffällige Augensymmetrie und diese detaillierten Hautmerkmale sprechen für eine geringe Fälschungswahrscheinlichkeit."
  }
};

export default function App() {

  const [screen, setScreen] = useState("intro");
  const [introStep, setIntroStep] = useState(0);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [shuffledVideos, setShuffledVideos] = useState([]);


  const [responses, setResponses] = useState([]);


  const [comparisons, setComparisons] = useState({
    understandability: 3,
    expectation: 3,
    trust: 3,
    decision: 3,
    persuasion: 3,
    cognitive_effort: 3
  });

  const mainScrollRef = useRef(null);

  // --- 2. INITIALISIERUNG ---
  useEffect(() => {
    const filteredData = VIDEO_DATA.filter(v => v.video_filename !== "828.mp4");
    setShuffledVideos(shuffleArray(filteredData).slice(0, 10));
  }, []);

  const selectedVideo = shuffledVideos[currentIndex];
  const isLastVideo = currentIndex === shuffledVideos.length - 1;

  const currentVideo = screen === "tutorial" ? TUTORIAL_VIDEO : selectedVideo;


  const questions = [
    {
      id: "understandability",
      left: "Die Heatmap war verständlicher für mich.",
      right: "Die LLM-generierte Erklärung war verständlicher für mich."
    },
    {
      id: "expectation",
      left: "Die Heatmap hat meine Erwartungen eher getroffen.",
      right: "Die LLM-Erklärung hat meine Erwartungen eher getroffen."
    },
    {
      id: "trust",
      left: "Die Heatmap hat mir mehr Vertrauen in die Entscheidung der KI gegeben.",
      right: "Die LLM-Erklärung hat mir mehr Vertrauen in die Entscheidung der KI gegeben."
    },
    {
      id: "decision",
      left: "Die Heatmap hat mir geholfen, eine Entscheidung zu treffen / meine Entscheidung gefestigt.",
      right: "Die LLM-Erklärung hat mir geholfen, eine Entscheidung zu treffen / meine Entscheidung gefestigt."
    },
    {
      id: "persuasion",
      left: "Die Heatmap hat mich mehr überzeugt / beeinflusst über die Authentizität / Manipulation des Videos.",
      right: "Die LLM-Erklärung hat mich mehr überzeugt / beeinflusst über die Authentizität / Manipulation des Videos."
    },
    {
      id: "cognitive_effort",
      left: "Die Heatmap war kognitiv anstrengender / mit mehr Aufwand zu verstehen.",
      right: "Die LLM-Erklärung war kognitiv anstrengender / mit mehr Aufwand zu verstehen."
    }
  ];

  const handleComparisonChange = (questionId, value) => {
    setComparisons((prev) => ({
      ...prev,
      [questionId]: value
    }));
  };


  const handleNextVideo = () => {
    if (screen === "analysis") {
      const currentResponse = {
        video_id: selectedVideo.id,
        video_filename: selectedVideo.video_filename,
        presentation_index: currentIndex + 1,
        comparisons: { ...comparisons }
      };
      setResponses((prev) => [...prev, currentResponse]);
    }

    setComparisons({
      understandability: 3,
      expectation: 3,
      trust: 3,
      decision: 3,
      persuasion: 3,
      cognitive_effort: 3
    });

    if (!isLastVideo) {
      setCurrentIndex((prev) => prev + 1);


      if (mainScrollRef.current) {
        mainScrollRef.current.scrollTo({ top: 0, behavior: "smooth" });
      }
    } else {
      setScreen("thanks");
    }
  };

  const handleTutorialFinished = () => {
    setScreen("analysis");
    if (mainScrollRef.current) {
      mainScrollRef.current.scrollTo({ top: 0, behavior: "instant" });
    }
  };


  if (screen === "intro") {
    return (
      <main className="min-h-screen bg-base-200 flex items-center justify-center p-4">
        <div className="card w-full max-w-3xl bg-base-100 shadow-2xl min-h-[450px] flex flex-col overflow-hidden">
          <div className="card-body items-center text-center py-12">
            <h1 className="text-4xl font-black text-primary mb-8 tracking-tighter">Deepfake Study</h1>

            {/* STEP 0: EXPLANATION */}
            {introStep === 0 && (
              <div className="flex flex-col items-center animate-in slide-in-from-right duration-500">
                <p className="text-lg max-w-md mb-10 leading-relaxed">
                  Willkommen! In dieser wissenschaftlichen Evaluation untersuchen wir die Auswirkung zweier verschiedener Deepfake Detektions Erklärungsvarianten.
                </p>
                <button className="btn btn-primary btn-wide" onClick={() => setIntroStep(1)}>Zu den Anweisungen</button>
              </div>
            )}

            {/* STEP 1: INSTRUCTIONS */}
            {introStep === 1 && (
              <div className="flex flex-col items-center animate-in slide-in-from-right duration-500 w-full">
                <p className="text-left max-w-md mb-10 opacity-80 text-sm leading-relaxed">
                  1. Ihnen werden gleich nacheinander verschiedene Videos präsentiert.<br />
                  2. Nutzen Sie die eingeblendete KI-Heatmap und den Textbericht zur Analyse.<br />
                  3. Beantworten Sie nach jedem Video die vergleichenden Fragen am unteren Ende der Seite.<br />
                  4. Wir starten nun mit einem kurzen, interaktiven Probedurchgang (Tutorial).
                </p>
                <div className="flex gap-4">
                  <button className="btn btn-outline" onClick={() => setIntroStep(0)}>Zurück</button>
                  <button className="btn btn-primary px-10" onClick={() => setIntroStep(2)}>Verstanden</button>
                </div>
              </div>
            )}

            {/* STEP 2: START TUTORIAL */}
            {introStep === 2 && (
              <div className="flex flex-col items-center animate-in zoom-in duration-500">
                <h2 className="text-2xl font-bold text-primary mb-4">Bereit für das Tutorial?</h2>
                <p className="text-sm opacity-60 max-w-sm mb-8">
                  Nutzen Sie diesen Probedurchgang, um sich mit dem Interface und den Skalen vertraut zu machen. Dieser Fall zählt nicht zur Auswertung.
                </p>
                <div className="flex gap-4">
                  <button className="btn btn-ghost" onClick={() => setIntroStep(1)}>Zurück</button>
                  <button
                    className="btn btn-primary px-12 shadow-lg text-white font-bold"
                    onClick={() => setScreen("tutorial")}
                  >
                    PROBEDURCHGANG STARTEN
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>
    );
  }

  if (screen === "thanks") {
    return (
      <main className="min-h-screen bg-base-200 flex items-center justify-center p-4">
        <div className="card w-full max-w-3xl bg-base-100 shadow-2xl p-8 text-center py-16 animate-in zoom-in duration-500">
          <h1 className="text-5xl font-black text-primary mb-4 animate-bounce">Vielen Dank!</h1>
          <p className="opacity-70 text-lg mb-8">Sie haben alle Fälle erfolgreich bearbeitet. Bitte kopieren Sie Ihre Ergebnisse und fügen Sie sie in das Auswertungstool ein.</p>

          <div className="bg-base-200 p-4 rounded-2xl text-left mb-6 font-mono text-xs max-h-48 overflow-y-auto border border-base-300">
            {JSON.stringify(responses, null, 2)}
          </div>

          <button
            className="btn btn-success btn-lg text-white shadow-lg w-full flex gap-2"
            onClick={() => {
              navigator.clipboard.writeText(JSON.stringify(responses, null, 2));
              alert("Kopiert! Fügen Sie die Daten jetzt in Ihr Auswertungs-Dokument ein.");
            }}
          >
            Studiendaten Kopieren
          </button>
        </div>
      </main>
    );
  }

  if (!currentVideo) return null;

  const isTutorialMode = screen === "tutorial";

  return (
    <main
      ref={mainScrollRef}
      className="h-screen w-screen overflow-y-scroll snap-y snap-mandatory bg-base-200 scroll-smooth"
    >


      <section className="snap-start w-full h-screen flex flex-col justify-between p-6 md:p-8 max-w-7xl mx-auto overflow-hidden">


        <div className="flex justify-between items-center bg-base-100 p-4 rounded-2xl shadow-sm border border-base-300">
          {isTutorialMode ? (
            <span className="font-bold text-primary flex items-center gap-1"> Probedurchgang (Tutorial)</span>
          ) : (
            <span className="font-bold opacity-50">Fall {currentIndex + 1} von {shuffledVideos.length}</span>
          )}

          <div className={`badge ${isTutorialMode ? 'badge-primary' : 'badge-neutral'} font-mono`}>
            {isTutorialMode ? "Beispiel-Fall" : `Video-ID: ${currentVideo.id}`}
          </div>
        </div>


        <div className="flex-1 flex items-center justify-center py-4 animate-in fade-in duration-300">
          <div className="card bg-base-100 shadow-xl border border-base-300 overflow-hidden w-full max-w-3xl aspect-video">
            <figure className="bg-black w-full h-full">
              <video key={currentVideo.id} src={`/videos/${currentVideo.video_filename}`} controls className="w-full h-full" />
            </figure>
            <div className="p-2 text-center text-[10px] font-bold opacity-50 uppercase border-t border-base-200 bg-base-100">Original Video</div>
          </div>
        </div>


        <div className="flex flex-col items-center gap-1 opacity-50 animate-bounce pb-2">
          <span className="text-[10px] font-bold uppercase tracking-wider">
            {isTutorialMode ? "Scrollen für Beispiel-Analyse" : "Scrollen für KI-Analyse"}
          </span>
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={3} stroke="currentColor" className="w-5 h-5">
            <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 8.25l-7.5 7.5-7.5-7.5" />
          </svg>
        </div>

      </section>


      <section className="snap-start w-full h-screen flex flex-col justify-between p-6 md:p-8 max-w-7xl mx-auto overflow-hidden">


        <div className="text-center opacity-40 text-[10px] font-bold uppercase tracking-widest pt-2">
          {isTutorialMode ? "Erklärungen (Beispiel)" : "Erklärungen"}
        </div>


        <div className="flex-1 grid grid-cols-1 md:grid-cols-2 gap-8 items-stretch my-4 overflow-hidden">


          <div className="card bg-base-100 shadow-xl border border-base-300 overflow-hidden animate-in fade-in duration-300 h-full flex flex-col">
            <figure className="bg-base-200 flex-1 relative overflow-hidden">
              <img src={currentVideo.heatmap_url} className="absolute inset-0 w-full h-full object-contain" alt="Heatmap" />
            </figure>
            <div className="p-3 text-center text-[10px] font-bold opacity-50 uppercase border-t border-base-200">Heatmap (Grad-CAM)</div>
          </div>


          <div className="card bg-base-100 shadow-xl border border-base-300 animate-in fade-in duration-300 h-full flex flex-col overflow-hidden">
            <div className="card-body p-6 flex-1 flex flex-col justify-between overflow-hidden">
              <div className="flex-1 flex flex-col overflow-hidden">
                <h3 className="text-xs font-bold uppercase opacity-60 mb-3 tracking-wider">Analysebericht</h3>
                {currentVideo.explanations && currentVideo.explanations.layperson ? (
                  <div className="text-sm md:text-base leading-relaxed text-base-content bg-base-200 p-6 rounded-2xl flex-1 overflow-y-auto min-h-[380px] font-medium shadow-inner">
                    {renderMarkdown(currentVideo.explanations.layperson)}
                  </div>
                ) : (
                  <div className="text-sm italic opacity-40 text-center p-12 flex-1 flex items-center justify-center bg-base-200 rounded-2xl">Kein Analysebericht verfügbar</div>
                )}
              </div>
            </div>
            <div className="p-3 text-center text-[10px] font-bold opacity-50 uppercase border-t border-base-200">Generierte Text-Erklärung</div>
          </div>

        </div>


        <div className="flex flex-col items-center gap-1 opacity-50 animate-bounce pb-2">
          <span className="text-[10px] font-bold uppercase tracking-wider">Scrollen für Bewertung</span>
          <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={3} stroke="currentColor" className="w-5 h-5">
            <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 8.25l-7.5 7.5-7.5-7.5" />
          </svg>
        </div>

      </section>


      <section className="snap-start w-full h-screen flex flex-col justify-between p-6 md:p-8 max-w-7xl mx-auto overflow-y-auto">


        <div className="text-center pt-2 mb-2">
          <h3 className="text-lg font-bold text-primary flex items-center justify-center gap-2">Vergleichende Bewertung</h3>

        </div>


        <div className="hidden md:flex items-center justify-between gap-4 max-w-5xl mx-auto w-full px-8 mb-1 opacity-50 text-[10px] font-black uppercase tracking-widest">
          <div className="w-5/12 text-left">Fokus: Visualisierung (Heatmap)</div>
          <div className="w-2/12 flex justify-between px-2 text-primary font-black">
            <span>◀ Heatmap</span>
            <span>LLM ▶</span>
          </div>
          <div className="w-5/12 text-right">Fokus: Sprachlicher Bericht (LLM)</div>
        </div>


        <div className="flex-1 flex flex-col gap-6 my-2 max-w-5xl mx-auto w-full">
          {questions.map((q) => (
            <div key={q.id} className="flex flex-col md:flex-row items-center justify-between gap-4 bg-base-100 p-6 md:p-8 rounded-2xl shadow-md border border-base-300">


              <div className="text-sm md:text-base font-semibold text-left md:w-5/12 leading-snug text-base-content/85">
                {q.left}
              </div>


              <div className="flex items-center justify-center md:w-2/12">
                <div className="flex gap-3">
                  {[1, 2, 3, 4, 5].map((val) => (
                    <label key={val} className="flex flex-col items-center gap-1 cursor-pointer">
                      <input
                        type="radio"
                        name={`comp-${q.id}`}
                        className={`radio radio-md ${val === 3 ? "radio-secondary" : "radio-primary"}`}
                        checked={comparisons[q.id] === val}
                        onChange={() => handleComparisonChange(q.id, val)}
                      />
                      <span className="text-[9px] font-mono opacity-60 font-black mt-1">
                        {val === 3 ? "Ausgeglichen" : val}
                      </span>
                    </label>
                  ))}
                </div>
              </div>


              <div className="text-sm md:text-base font-semibold text-right md:w-5/12 leading-snug text-base-content/85">
                {q.right}
              </div>

            </div>
          ))}
        </div>


        <div className="flex justify-center pb-4 mt-6">
          {isTutorialMode ? (
            <button
              className="btn btn-success text-white btn-wide btn-lg shadow-xl animate-pulse font-bold"
              onClick={handleTutorialFinished}
            >
              Studie starten
            </button>
          ) : (
            <button
              className="btn btn-primary btn-wide btn-lg shadow-xl"
              onClick={handleNextVideo}
            >
              {isLastVideo ? "Studie abschließen" : "Nächstes Video →"}
            </button>
          )}
        </div>

      </section>

    </main>
  );
}