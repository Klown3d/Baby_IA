import React, { useState, useRef, useEffect, useCallback } from 'react';
import Webcam from 'react-webcam';
import { Camera, Cpu, Settings, Database, Activity, Info, X, Check, Loader2, RefreshCw, Trash2, LayoutGrid, Eye } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import axios from 'axios';

const WS_URL = 'ws://localhost:8000/ws';
const API_URL = 'http://localhost:8000';

function App() {
  const [status, setStatus] = useState<string>('Disconnected');
  const [recognition, setRecognition] = useState<string>('Waiting...');
  const [confidence, setConfidence] = useState<number>(0);
  const [isConnected, setIsConnected] = useState(false);
  const [isLearning, setIsLearning] = useState(false);
  const [isDashboardOpen, setIsDashboardOpen] = useState(false);
  const [learningStep, setLearningStep] = useState<number>(0);
  const [newLabel, setNewLabel] = useState('');
  const [logs, setLogs] = useState<string[]>(['[11:21:00] Neural engine online']);
  const [stats, setStats] = useState({ total_objects: 0, last_training: 'Never' });
  const [objects, setObjects] = useState<any[]>([]);
  
  const webcamRef = useRef<Webcam>(null);
  const ws = useRef<WebSocket | null>(null);

  const addLog = (msg: string) => {
    const time = new Date().toLocaleTimeString([], { hour12: false });
    setLogs(prev => [`[${time}] ${msg}`, ...prev].slice(0, 10));
  };

  const fetchStats = async () => {
    try {
      const response = await axios.get(`${API_URL}/stats`);
      setStats(response.data);
    } catch (e) { console.error(e); }
  };

  const fetchObjects = async () => {
    try {
      const response = await axios.get(`${API_URL}/objects`);
      setObjects(response.data);
    } catch (e) { console.error(e); }
  };

  const deleteObject = async (label: string) => {
    if (!window.confirm(`Are you sure you want to delete ${label}?`)) return;
    try {
      await axios.delete(`${API_URL}/objects/${label}`);
      addLog(`Object purged: ${label}`);
      fetchObjects();
      fetchStats();
    } catch (e) { console.error(e); }
  };

  const connectWS = useCallback(() => {
    ws.current = new WebSocket(WS_URL);
    ws.current.onopen = () => {
      setStatus('Connected');
      setIsConnected(true);
      addLog('Neural link established');
      fetchStats();
    };
    ws.current.onclose = () => {
      setStatus('Disconnected');
      setIsConnected(false);
      addLog('Connection lost. Reconnecting...');
      setTimeout(connectWS, 3000);
    };
    ws.current.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.status === 'success') {
        setRecognition(data.label);
        setConfidence(data.confidence);
      } else if (data.status === 'learned_shot') {
        if (data.shot === 5) {
          addLog(`Sequence complete: ${data.label}`);
          setIsLearning(false);
          setLearningStep(0);
          setNewLabel('');
          fetchStats();
        } else {
          setLearningStep(data.shot + 1);
        }
      }
    };
  }, []);

  useEffect(() => {
    connectWS();
    return () => ws.current?.close();
  }, [connectWS]);

  useEffect(() => {
    const interval = setInterval(() => {
      if (isConnected && !isLearning && !isDashboardOpen && webcamRef.current && ws.current?.readyState === WebSocket.OPEN) {
        const imageSrc = webcamRef.current.getScreenshot();
        if (imageSrc) ws.current.send(JSON.stringify({ type: 'frame', frame: imageSrc }));
      }
    }, 300);
    return () => clearInterval(interval);
  }, [isConnected, isLearning, isDashboardOpen]);

  const startMultiShot = async () => {
    if (!newLabel.trim() || !webcamRef.current || !ws.current) return;
    setLearningStep(1);
    addLog(`Initiating induction: ${newLabel}`);
    for (let i = 1; i <= 5; i++) {
      setLearningStep(i);
      const imageSrc = webcamRef.current.getScreenshot();
      if (imageSrc) ws.current.send(JSON.stringify({ type: 'learn', label: newLabel, frame: imageSrc, shot: i }));
      await new Promise(r => setTimeout(r, 400));
    }
  };

  return (
    <div className="h-screen w-full premium-gradient text-slate-100 flex flex-col overflow-hidden font-sans">
      {/* Navbar */}
      <header className="h-16 flex items-center justify-between px-6 glass-morphism border-b border-white/10 z-20 shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 bg-blue-600 rounded-lg flex items-center justify-center shadow-lg shadow-blue-500/20">
            <Cpu className="w-5 h-5 text-white" />
          </div>
          <h1 className="text-lg font-bold tracking-tight uppercase tracking-wider">Baby <span className="text-blue-500">Vision</span></h1>
        </div>
        <div className="flex items-center gap-6">
          <button 
            onClick={() => { setIsDashboardOpen(true); fetchObjects(); }}
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-white/5 border border-white/10 text-[10px] hover:bg-white/10 transition-all font-bold uppercase tracking-widest"
          >
            <LayoutGrid className="w-4 h-4 text-blue-400" />
            Dashboard
          </button>
          <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-white/5 border border-white/10 text-[10px]">
            <div className={`w-1.5 h-1.5 rounded-full ${isConnected ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`} />
            <span className="opacity-70 font-bold uppercase tracking-widest">{status}</span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 flex min-h-0 p-4 lg:p-6 gap-6 overflow-hidden">
        <section className="flex-[2] relative flex flex-col min-w-0">
          <div className="flex-1 rounded-2xl overflow-hidden glass-morphism relative border border-white/10 shadow-2xl bg-black">
            <Webcam audio={false} ref={webcamRef} screenshotFormat="image/jpeg" className="w-full h-full object-cover" />
            <div className="absolute inset-0 pointer-events-none p-6 flex flex-col justify-between">
              <div className="flex justify-between items-start">
                <div className="px-3 py-2 glass-morphism rounded-xl border border-white/10 flex items-center gap-2"><Activity className="w-4 h-4 text-blue-400" /><span className="text-[10px] uppercase tracking-widest opacity-70 font-bold">Neural Stream</span></div>
                <div className="text-right glass-morphism px-3 py-1 rounded-lg text-[10px] font-mono opacity-50 border border-white/5 uppercase">v4.0.0 // Dashboard Core</div>
              </div>
              <AnimatePresence mode="wait">
                <motion.div key={recognition} initial={{ opacity: 0, scale: 0.9, y: 20 }} animate={{ opacity: 1, scale: 1, y: 0 }}
                  className="self-center px-12 py-6 glass-morphism rounded-2xl border border-blue-500/30 flex flex-col items-center gap-1 shadow-[0_0_80px_-20px_rgba(59,130,246,0.5)] backdrop-blur-2xl"
                >
                  <span className="text-[9px] uppercase tracking-[0.4em] text-blue-400 font-black mb-1">Recognition Active</span>
                  <span className={`text-5xl font-black tracking-tight ${recognition === 'Unknown' ? 'text-white/20 italic' : 'text-white'}`}>{recognition}</span>
                  {recognition !== 'Unknown' && <div className="mt-4 w-40 h-1.5 bg-white/5 rounded-full overflow-hidden"><motion.div initial={{ width: 0 }} animate={{ width: `${confidence * 100}%` }} className="h-full bg-blue-500 shadow-[0_0_10px_#3b82f6]" /></div>}
                </motion.div>
              </AnimatePresence>
              <div className="flex justify-between items-end"><div className="flex flex-col gap-1"><div className="w-40 h-0.5 bg-white/10 rounded-full overflow-hidden"><motion.div animate={{ x: [-160, 160] }} transition={{ repeat: Infinity, duration: 2, ease: "linear" }} className="w-1/2 h-full bg-blue-500/40" /></div><span className="text-[8px] uppercase tracking-widest opacity-30 font-bold">Encrypted Feed</span></div></div>
            </div>
          </div>
        </section>

        <aside className="w-80 flex flex-col gap-4 shrink-0">
          <div className="p-6 glass-morphism rounded-2xl border border-white/10 flex flex-col gap-5">
            <div className="flex items-center gap-3"><Database className="w-5 h-5 text-amber-400" /><h3 className="font-bold text-[10px] tracking-widest uppercase opacity-80">Knowledge Base</h3></div>
            <div className="space-y-4">
              <div className="bg-white/5 p-4 rounded-xl border border-white/5">
                <div className="flex justify-between items-center text-[10px] mb-2"><span className="opacity-50 uppercase tracking-wider">Last Entry</span><span className="font-mono text-amber-400 font-bold uppercase">{stats.last_training ? new Date(stats.last_training).toLocaleTimeString() : 'N/A'}</span></div>
                <div className="w-full h-1.5 bg-white/10 rounded-full overflow-hidden"><motion.div animate={{ opacity: [0.3, 0.6, 0.3] }} transition={{ duration: 2, repeat: Infinity }} className="w-full h-full bg-amber-500/40" /></div>
              </div>
              <div className="flex justify-between items-center px-2"><span className="text-[10px] opacity-40 uppercase tracking-widest font-bold">Identified</span><span className="text-xl font-mono font-black text-white">{stats.total_objects}</span></div>
            </div>
          </div>
          <div className="p-6 glass-morphism rounded-2xl border border-white/10 flex-1 flex flex-col min-h-0">
            <div className="flex items-center gap-3 mb-5 shrink-0"><Activity className="w-5 h-5 text-blue-400" /><h3 className="font-bold text-[10px] tracking-widest uppercase opacity-80">System Logs</h3></div>
            <div className="flex-1 overflow-y-auto space-y-3 pr-2 custom-scrollbar">
              {logs.map((log, i) => (
                <motion.div initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} key={i} className="flex gap-3 text-[10px] font-mono leading-relaxed"><span className="opacity-20 shrink-0">{log.split(' ')[0]}</span><span className="opacity-60">{log.split(' ').slice(1).join(' ')}</span></motion.div>
              ))}
            </div>
          </div>
          <motion.button 
            whileHover={{ scale: 1.02 }} whileTap={{ scale: 0.98 }} onClick={() => setIsLearning(true)} disabled={!isConnected}
            className={`w-full py-6 rounded-2xl font-black text-[10px] tracking-[0.3em] uppercase shadow-2xl flex items-center justify-center gap-4 transition-all ${isConnected ? 'bg-blue-600 text-white shadow-blue-500/30' : 'bg-white/5 text-white/20 cursor-not-allowed'}`}
          >
            <Camera className="w-5 h-5" /> Learn Object
          </motion.button>
        </aside>
      </main>

      {/* Dashboard Modal */}
      <AnimatePresence>
        {isDashboardOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-6 lg:p-12 bg-premium-dark/95 backdrop-blur-2xl">
            <motion.div initial={{ opacity: 0, y: 50 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 50 }}
              className="w-full h-full max-w-6xl glass-morphism border border-white/10 rounded-[3rem] overflow-hidden flex flex-col"
            >
              <div className="p-10 border-b border-white/5 flex justify-between items-center bg-white/[0.02]">
                <div><h2 className="text-4xl font-black tracking-tighter">Knowledge <span className="text-blue-500">Dashboard</span></h2><p className="text-[10px] opacity-40 tracking-[0.4em] uppercase mt-1 font-bold">Neural Bank Repository</p></div>
                <button onClick={() => setIsDashboardOpen(false)} className="w-14 h-14 bg-white/5 hover:bg-white/10 rounded-2xl flex items-center justify-center transition-all border border-white/5"><X className="w-6 h-6 opacity-50" /></button>
              </div>
              <div className="flex-1 overflow-y-auto p-10 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6 custom-scrollbar">
                {objects.map((obj) => (
                  <motion.div key={obj.label} initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} className="glass-morphism rounded-3xl border border-white/10 overflow-hidden group">
                    <div className="aspect-video relative overflow-hidden bg-black/40">
                      {obj.preview_url ? (
                        <img src={`${API_URL}${obj.preview_url}`} className="w-full h-full object-cover group-hover:scale-110 transition-transform duration-500 opacity-60 group-hover:opacity-100" />
                      ) : (
                        <div className="w-full h-full flex items-center justify-center opacity-20"><Eye className="w-12 h-12" /></div>
                      )}
                      <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-transparent to-transparent opacity-60" />
                    </div>
                    <div className="p-6">
                      <h4 className="text-lg font-black tracking-tight mb-1 truncate">{obj.label}</h4>
                      <p className="text-[10px] opacity-40 font-bold uppercase tracking-widest">{obj.image_count} vectors stored</p>
                      <div className="mt-6 flex gap-3">
                        <button onClick={() => deleteObject(obj.label)} className="flex-1 py-3 bg-red-500/10 hover:bg-red-500/20 text-red-500 rounded-xl transition-all flex items-center justify-center gap-2 text-[10px] font-bold uppercase tracking-widest border border-red-500/10">
                          <Trash2 className="w-4 h-4" /> Purge
                        </button>
                      </div>
                    </div>
                  </motion.div>
                ))}
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Learning Modal (Omitted for brevity, keeping same as before) */}
      <AnimatePresence>
        {isLearning && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-6 bg-premium-dark/90 backdrop-blur-xl">
            <motion.div initial={{ opacity: 0, scale: 0.95, y: 30 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.95, y: 30 }}
              className="w-full max-w-xl glass-morphism border border-white/10 rounded-[2.5rem] overflow-hidden shadow-2xl"
            >
              <div className="p-10 text-center">
                <div className="mb-8"><h2 className="text-3xl font-black tracking-tight">Neural Induction</h2><p className="text-[10px] opacity-40 tracking-[0.2em] uppercase mt-1 font-bold">Synchronizing patterns</p></div>
                <div className="space-y-8">
                  <div className="relative aspect-video rounded-3xl overflow-hidden border border-white/10 bg-black/60 shadow-inner">
                    <Webcam audio={false} className={`w-full h-full object-cover transition-all duration-700 ${learningStep > 0 ? 'blur-sm scale-105' : ''}`} />
                    <AnimatePresence>{learningStep > 0 && (<motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="absolute inset-0 flex flex-col items-center justify-center bg-blue-600/20"><RefreshCw className="w-12 h-12 text-blue-400 animate-spin mb-4" /><span className="text-sm font-black tracking-[0.2em] uppercase text-blue-400">Capturing {learningStep}/5</span></motion.div>)}</AnimatePresence>
                  </div>
                  <input type="text" disabled={learningStep > 0} value={newLabel} onChange={(e) => setNewLabel(e.target.value)} placeholder="OBJECT_ID"
                    className="w-full bg-white/5 border border-white/10 rounded-2xl px-8 py-5 outline-none focus:border-blue-500/50 text-center font-bold text-lg tracking-widest uppercase"
                  />
                  <div className="flex gap-4">
                    <button disabled={learningStep > 0} onClick={() => setIsLearning(false)} className="flex-1 py-5 rounded-2xl font-bold text-[10px] uppercase bg-white/5">Abort</button>
                    <button onClick={startMultiShot} disabled={!newLabel.trim() || learningStep > 0} className="flex-[2] py-5 rounded-2xl font-black text-[10px] uppercase bg-blue-600 shadow-2xl shadow-blue-500/20 flex items-center justify-center gap-3">
                      {learningStep > 0 ? <Loader2 className="w-5 h-5 animate-spin" /> : <Check className="w-5 h-5" />} Start Protocol
                    </button>
                  </div>
                </div>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </div>
  );
}

export default App;
