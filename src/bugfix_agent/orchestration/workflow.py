from __future__ import annotations
from datetime import datetime, timezone
from typing import Any
from langgraph.graph import END, START, StateGraph
from bugfix_agent.agents.bug_detection_agent import BugDetectionAgent
from bugfix_agent.agents.fix_validation_agent import FixValidationAgent
from bugfix_agent.agents.planning_agent import PlanningAgent
from bugfix_agent.agents.root_cause_agent import RootCauseAnalysisAgent
from bugfix_agent.orchestration.state import WorkflowState

class BugDetectionWorkflow:
    """Four-agent workflow: planning -> ML detection -> root cause -> fix/validation."""
    def __init__(self, model: Any):
        self.planning_agent = PlanningAgent()
        self.detection_agent = BugDetectionAgent(model)
        self.root_cause_agent = RootCauseAnalysisAgent()
        self.fix_agent = FixValidationAgent()
        graph = StateGraph(WorkflowState)
        graph.add_node("agent_1_planning", self._planning_node)
        graph.add_node("agent_2_bug_detection", self._detection_node)
        graph.add_node("agent_3_root_cause", self._root_cause_node)
        graph.add_node("agent_4_fix_validation", self._fix_node)
        graph.add_node("workflow_failure", self._failure_node)
        graph.add_edge(START, "agent_1_planning")
        graph.add_conditional_edges("agent_1_planning", self._route, {"continue": "agent_2_bug_detection", "error": "workflow_failure"})
        graph.add_conditional_edges("agent_2_bug_detection", self._route, {"continue": "agent_3_root_cause", "error": "workflow_failure"})
        graph.add_conditional_edges("agent_3_root_cause", self._route, {"continue": "agent_4_fix_validation", "error": "workflow_failure"})
        graph.add_edge("agent_4_fix_validation", END)
        graph.add_edge("workflow_failure", END)
        self.graph = graph.compile()
    @staticmethod
    def _trace(state, agent, status, detail):
        trace = list(state.get("trace", []))
        trace.append({"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                      "component": agent, "status": status, "detail": detail})
        return trace
    def _planning_node(self, state):
        try:
            prepared = self.planning_agent.prepare(state.get("record", {}))
            return {"prepared_record": prepared, "status": "agent_1_complete",
                    "trace": self._trace(state, "Agent 1 – Planning and Data Collection", "completed", "Input validated and normalised.")}
        except Exception as exc:
            return {"status": "failed", "error": str(exc),
                    "trace": self._trace(state, "Agent 1 – Planning and Data Collection", "failed", str(exc))}
    def _detection_node(self, state):
        try:
            prediction = self.detection_agent.analyse(state["prepared_record"])
            return {"prediction": prediction, "status": "agent_2_complete",
                    "trace": self._trace(state, "Agent 2 – Bug Detection and Classification", "completed", "Random Forest prediction generated.")}
        except Exception as exc:
            return {"status": "failed", "error": str(exc),
                    "trace": self._trace(state, "Agent 2 – Bug Detection and Classification", "failed", str(exc))}
    def _root_cause_node(self, state):
        try:
            report = self.root_cause_agent.analyse(state["prepared_record"], state["prediction"])
            return {"root_cause_report": report, "status": "agent_3_complete",
                    "trace": self._trace(state, "Agent 3 – Root Cause Analysis", "completed", "AST patterns and supplied diagnostics analysed.")}
        except Exception as exc:
            return {"status": "failed", "error": str(exc),
                    "trace": self._trace(state, "Agent 3 – Root Cause Analysis", "failed", str(exc))}
    def _fix_node(self, state):
        report = self.fix_agent.analyse(state["prepared_record"], state["prediction"], state["root_cause_report"])
        return {"fix_report": report, "status": "completed",
                "trace": self._trace(state, "Agent 4 – Fix Recommendation and Validation", "completed", "Recommendations and validation summary generated.")}
    @staticmethod
    def _failure_node(state):
        return {"status": "failed", "trace": BugDetectionWorkflow._trace(state, "LangGraph Controller", "failed", state.get("error", "Unknown error."))}
    @staticmethod
    def _route(state):
        return "error" if state.get("status") == "failed" else "continue"
    def run(self, record: dict[str, Any]) -> dict[str, Any]:
        return dict(self.graph.invoke({"record": record, "trace": [], "status": "started"}))
