// Tier 3/4 background jobs: submit, live progress over Server-Sent Events, cancel, refresh the graph when done.
import { create } from "zustand";
import { api, type Job, type JobEvent, type ProfileResult, type WeightsResult } from "./api";
import { useStore } from "./store";

interface JobsState {
  pid: string | null;
  jobs: Job[];
  logs: Record<string, string[]>;
  weights: WeightsResult | null;
  profile: ProfileResult | null;
  toast: string | null;
  error: string | null;
  load: (pid: string) => Promise<void>;
  submit: (pid: string, kind: "weights" | "profile", params: Record<string, unknown>) => Promise<boolean>;
  cancel: (id: string) => Promise<void>;
  loadResults: (pid: string) => Promise<void>;
  set: (s: Partial<JobsState>) => void;
}

const streams = new Map<string, EventSource>();

export const useJobs = create<JobsState>((set, get) => {
  const upsert = (job: Job) => {
    const jobs = get().jobs.filter((j) => j.id !== job.id);
    set({ jobs: [job, ...jobs].sort((a, b) => b.created - a.created) });
  };

  const finished = async (job: Job) => {
    streams.get(job.id)?.close();
    streams.delete(job.id);
    upsert(job);
    if (job.status !== "done") {
      if (job.status === "failed") set({ toast: `${job.title} failed: ${job.error ?? ""}` });
      return;
    }
    // the server merged the result into the project IR: pull it (no re-analysis)
    const { project } = useStore.getState();
    if (project === job.project) {
      try { useStore.setState({ ir: await api.ir(job.project) }); } catch { /* keep the old graph */ }
    }
    await get().loadResults(job.project);
    set({ toast: `${job.title}: done${job.cached ? " (cached)" : ""}. Results are in the Lab tab.` });
  };

  const follow = (job: Job) => {
    if (streams.has(job.id) || job.status === "done" || job.status === "failed" || job.status === "cancelled") return;
    const es = new EventSource(`/api/jobs/${job.id}/events`);
    streams.set(job.id, es);
    es.onmessage = (m) => {
      const ev = JSON.parse(m.data) as JobEvent;
      const cur = get().jobs.find((j) => j.id === job.id);
      if (!cur) return;
      if (ev.event === "progress") upsert({ ...cur, pct: ev.pct ?? cur.pct, msg: ev.msg ?? cur.msg, status: "running" });
      else if (ev.event === "status") upsert({ ...cur, status: ev.status ?? cur.status });
      else if (ev.event === "log") set({ logs: { ...get().logs, [job.id]: [...(get().logs[job.id] ?? []), ev.msg ?? ""] } });
      else if (ev.event === "done") api.job(job.id).then(finished).catch(() => undefined);
    };
    es.onerror = () => { // connection dropped (server restart): fall back to one status poll
      es.close();
      streams.delete(job.id);
      setTimeout(() => api.job(job.id).then((j) => (j.status === "running" || j.status === "queued" ? follow(j) : finished(j)))
        .catch(() => undefined), 1500);
    };
  };

  return {
    pid: null, jobs: [], logs: {}, weights: null, profile: null, toast: null, error: null,
    load: async (pid) => {
      if (get().pid !== pid) set({ pid, jobs: [], weights: null, profile: null });
      try {
        const jobs = await api.jobs(pid);
        set({ jobs });
        jobs.forEach(follow);
      } catch { /* read-only bundle / older server */ }
      await get().loadResults(pid);
    },
    submit: async (pid, kind, params) => {
      set({ error: null });
      try {
        const job = await api.submitJob(pid, kind, params);
        upsert(job);
        if (job.status === "done") await finished(job);
        else follow(job);
        return true;
      } catch (e) {
        set({ error: e instanceof Error ? e.message : String(e) });
        return false;
      }
    },
    cancel: async (id) => {
      try { upsert((await api.cancelJob(id)).job); } catch (e) { set({ error: String(e) }); }
    },
    loadResults: async (pid) => {
      const [w, p] = await Promise.allSettled([api.weightsResult(pid), api.profileResult(pid)]);
      set({ weights: w.status === "fulfilled" ? w.value ?? null : null, profile: p.status === "fulfilled" ? p.value ?? null : null });
    },
    set: (s) => set(s),
  };
});
