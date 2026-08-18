/* Shell and the one piece of state the app has: whatever was last analysed.

   No router. There is one view, and with no auth there is no account area, no
   settings and no per-user history to route between -- the old nine-item nav
   pointed at eight pages that did not exist.

   State lives here rather than in Home so the top bar can name the current
   subject while Home renders it. */

import { useEffect, useRef, useState } from 'react';
import Sidebar from './components/Sidebar';
import Topbar from './components/Topbar';
import Home from './pages/Home';
import * as api from './api';

export default function App() {
  const [health, setHealth] = useState(null);
  const [model, setModel] = useState(null);
  const [races, setRaces] = useState([]);
  const [racesError, setRacesError] = useState(null);

  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(null);
  const [result, setResult] = useState(null);
  const [source, setSource] = useState(null);
  const [error, setError] = useState(null);

  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const jobId = useRef(null);

  useEffect(() => {
    api.getHealth()
      .then(setHealth)
      .catch(() => setHealth({ status: 'down', detail: 'Could not reach the API.' }));
    api.getModel().then(setModel).catch(() => {});
    api.getRaces()
      .then(setRaces)
      .catch((e) => setRacesError(e.message));
  }, []);

  async function run(starter, nextSource) {
    setBusy(true);
    setError(null);
    setResult(null);
    setProgress(null);
    setSource(nextSource);
    try {
      const { job_id } = await starter();
      jobId.current = job_id;
      const res = await api.waitForJob(job_id, setProgress);
      setResult(res);
    } catch (e) {
      setError(e.message);
      setSource(null);
    } finally {
      jobId.current = null;
      setBusy(false);
      setProgress(null);
    }
  }

  const analyseRace = (tag) =>
    run(() => api.analyseRace(tag, 'temporal'), {
      kind: 'race',
      tag,
      label: tag.replace(/_R$/, '').replace(/_/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2'),
    });

  const analyseVideo = (file, opts) =>
    run(() => api.analyseVideo(file, opts), { kind: 'video', label: file.name });

  function cancel() {
    if (jobId.current) api.cancelJob(jobId.current).catch(() => {});
  }

  function reset() {
    setResult(null);
    setSource(null);
    setError(null);
  }

  return (
    <div className="app-layout">
      <Sidebar
        health={health}
        model={model}
        races={races}
        isOpen={mobileNavOpen}
        onClose={() => setMobileNavOpen(false)}
      />
      <main className="main-content">
        <Topbar
          health={health}
          source={source}
          result={result}
          onReset={reset}
          onToggleNav={() => setMobileNavOpen(!mobileNavOpen)}
        />
        <div className="dashboard-scroll-area">
          <Home
            health={health}
            model={model}
            races={races}
            racesError={racesError}
            busy={busy}
            progress={progress}
            result={result}
            source={source}
            error={error}
            onAnalyseRace={analyseRace}
            onAnalyseVideo={analyseVideo}
            onCancel={cancel}
          />
        </div>
      </main>
    </div>
  );
}
