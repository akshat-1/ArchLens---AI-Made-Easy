import { Component, type ReactNode } from "react";

/** Contain a rendering error to one view instead of blanking the whole dashboard. */
export class ErrorBoundary extends Component<{ children: ReactNode; label: string }, { err: Error | null }> {
  state = { err: null as Error | null };
  static getDerivedStateFromError(err: Error) { return { err }; }
  componentDidCatch(err: Error) { console.error(`[${this.props.label}]`, err); }
  render() {
    if (!this.state.err) return this.props.children;
    return (
      <div className="centered" style={{ padding: 32 }}>
        <div className="err" role="alert">
          <b>{this.props.label} could not be displayed.</b> {this.state.err.message}{" "}
          <button className="btn sm" onClick={() => this.setState({ err: null })}>Retry</button>
        </div>
      </div>
    );
  }
}
