import { createRouter, createWebHistory } from "vue-router";
import BuiltinTasksView from "../views/BuiltinTasksView.vue";
import RcaChatView from "../views/RcaChatView.vue";
import EvidenceTypesView from "../views/EvidenceTypesView.vue";
import EvidenceTypeWorkspaceView from "../views/EvidenceTypeWorkspaceView.vue";
import InvestigationsView from "../views/InvestigationsView.vue";
import InvestigationCreateView from "../views/InvestigationCreateView.vue";
import InvestigationDetailView from "../views/InvestigationDetailView.vue";
import IncidentCreateView from "../views/IncidentCreateView.vue";
import IncidentsView from "../views/IncidentsView.vue";
import IncidentDetailView from "../views/IncidentDetailView.vue";
import RcaHistoryView from "../views/RcaHistoryView.vue";
import RcaHistoryDetailView from "../views/RcaHistoryDetailView.vue";
import RemediationWorkspaceView from "../views/RemediationWorkspaceView.vue";
import RemediationsView from "../views/RemediationsView.vue";
import RemediationExecutionView from "../views/RemediationExecutionView.vue";
import RemediationExecutionHistoryView from "../views/RemediationExecutionHistoryView.vue";
import RemediationExecutionHistoryDetailView from "../views/RemediationExecutionHistoryDetailView.vue";
import PipelineRunsView from "../views/PipelineRunsView.vue";
import ConfigSetListView from "../views/ConfigSetListView.vue";
import ConfigSetFormView from "../views/ConfigSetFormView.vue";
import PipelineListView from "../views/PipelineListView.vue";
import PipelineFormView from "../views/PipelineFormView.vue";
import PipelineRunDetailView from "../views/PipelineRunDetailView.vue";
import TaskListView from "../views/TaskListView.vue";
import TaskWorkspaceView from "../views/TaskWorkspaceView.vue";
import RagDocumentUploadView from "../views/RagDocumentUploadView.vue";
import RagWebScrapeView from "../views/RagWebScrapeView.vue";
import LoginView from "../views/LoginView.vue";
import AccountSettingsView from "../views/AccountSettingsView.vue";
import UserManagementView from "../views/UserManagementView.vue";
import ApiUnavailableView from "../views/ApiUnavailableView.vue";
import { ApiError, clearAuthToken, getAuthStatus, getAuthToken, getCurrentUser } from "../services/api";

import PromptSetsView from "../views/PromptSetsView.vue";
import PromptSetWorkspaceView from "../views/PromptSetWorkspaceView.vue";

import SkillsView from "../views/SkillsView.vue";
import SkillWorkspaceView from "../views/SkillWorkspaceView.vue";

declare module "vue-router" {
  interface RouteMeta {
    webuiLogin?: boolean;
    sessionUser?: { userid: string; role: string };
  }
}

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: "/api-unavailable", name: "api-unavailable", component: ApiUnavailableView },
    { path: "/skills/:category", component: SkillsView, meta: { requiresAuth: true } },
    { path: "/skills/:category/new", component: SkillWorkspaceView, meta: { requiresAuth: true } },
    { path: "/skills/:category/:id", component: SkillWorkspaceView, meta: { requiresAuth: true } },
    { path: "/prompt-sets", component: PromptSetsView, meta: { requiresAuth: true } },
    { path: "/prompt-sets/new", component: PromptSetWorkspaceView, meta: { requiresAuth: true, requiresPromptAuthor: true } },
    { path: "/prompt-sets/:id", component: PromptSetWorkspaceView, meta: { requiresAuth: true } },
    { path: "/builtin-collectors", redirect: { path: "/builtin-tasks", query: { kind: "collector" } } },
    { path: "/builtin-tasks", name: "builtin-tasks", component: BuiltinTasksView, meta: { requiresAuth: true } },
    { path: "/rca/history", name: "rca-history", component: RcaHistoryView, meta: { requiresAuth: true } },
    { path: "/rca/history/:id", name: "rca-history-detail", component: RcaHistoryDetailView, meta: { requiresAuth: true } },
    { path: "/rca/investigations/new", name: "investigation-create", component: InvestigationCreateView, meta: { requiresAuth: true } },
    { path: "/rca/investigations", name: "investigations", component: InvestigationsView, meta: { requiresAuth: true } },
    { path: "/rca/investigations/:id", component: InvestigationDetailView, meta: { requiresAuth: true } },
    { path: "/rca/incidents/new", name: "incident-create", component: IncidentCreateView, meta: { requiresAuth: true } },
    { path: "/rca/incidents", name: "incidents", component: IncidentsView, meta: { requiresAuth: true } },
    { path: "/rca/incidents/:id", name: "incident-detail", component: IncidentDetailView, meta: { requiresAuth: true } },
    { path: "/rca/evidence-types", name: "evidence-types", component: EvidenceTypesView, meta: { requiresAuth: true } },
    { path: "/rca/evidence-types/new", name: "evidence-type-create", component: EvidenceTypeWorkspaceView, meta: { requiresAuth: true } },
    { path: "/rca/evidence-types/:id", name: "evidence-type-detail", component: EvidenceTypeWorkspaceView, meta: { requiresAuth: true } },
    { path: "/rca/chat", name: "rca-chat", component: RcaChatView, meta: { requiresAuth: true } },
    { path: "/remediations/new", name: "remediation-create", component: RemediationWorkspaceView, meta: { requiresAuth: true } },
    { path: "/remediations", name: "remediations", component: RemediationsView, meta: { requiresAuth: true } },
    { path: "/remediations/execution-history", component: RemediationExecutionHistoryView, meta: { requiresAuth: true } },
    { path: "/remediations/execution-history/:executionId", component: RemediationExecutionHistoryDetailView, meta: { requiresAuth: true } },
    { path: "/remediations/execute", component: RemediationExecutionView, meta: { requiresAuth: true } },
    { path: "/remediations/:id", name: "remediation-detail", component: RemediationWorkspaceView, meta: { requiresAuth: true } },
    { path: "/login", name: "login", component: LoginView },
    { path: "/account", name: "account", component: AccountSettingsView, meta: { requiresAuth: true } },
    { path: "/users", name: "users", component: UserManagementView, meta: { requiresAuth: true, requiresAdmin: true } },
    { path: "/", redirect: "/quick-run" },
    { path: "/quick-run", name: "quick-run", component: PipelineRunsView },
    { path: "/config-sets", name: "config-sets", component: ConfigSetListView },
    { path: "/config-sets/new", name: "config-set-create", component: ConfigSetFormView },
    { path: "/config-sets/:id/edit", name: "config-set-edit", component: ConfigSetFormView },
    { path: "/pipelines", name: "pipelines", component: PipelineListView },
    { path: "/pipelines/new", name: "pipeline-create", component: PipelineFormView },
    { path: "/pipelines/:id/edit", name: "pipeline-edit", component: PipelineFormView },
    { path: "/pipeline-runs/:workflowId", name: "pipeline-run-detail", component: PipelineRunDetailView },
    { path: "/tasks", name: "tasks", component: TaskListView },
    { path: "/tasks/new", name: "task-create", component: TaskWorkspaceView },
    { path: "/tasks/:id", name: "task-workspace", component: TaskWorkspaceView },
    { path: "/rag/documents", name: "rag-documents", component: RagDocumentUploadView },
    { path: "/rag/web-scrape", name: "rag-web-scrape", component: RagWebScrapeView },
  ],
});

async function checkConnection<T>(request: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error("API request timed out")), 10000);
    });
    return await Promise.race([request, timeout]);
  } finally {
    clearTimeout(timer);
  }
}

router.beforeEach(async (to) => {
  if (to.name === "api-unavailable") return true;
  if (to.path.startsWith("/skills/") && !["investigation", "raw_log_correlation", "remediation"].includes(String(to.params.category))) return "/skills/investigation";
  const unavailable = { name: "api-unavailable", query: { redirect: to.fullPath }, replace: true };
  try {
    const status = await checkConnection(getAuthStatus());
    if (typeof status?.webui_login !== "boolean") return unavailable;
    to.meta.webuiLogin = status.webui_login;
  } catch {
    return unavailable;
  }
  if (!to.meta.webuiLogin) {
    return ["login", "account", "users"].includes(String(to.name)) ? "/quick-run" : true;
  }

  if (getAuthToken()) {
    try {
      const user = await checkConnection(getCurrentUser());
      if (!user?.userid || !user.role) return unavailable;
      to.meta.sessionUser = user;
      if (to.name === "login") return "/quick-run";
      if (to.meta.requiresPromptAuthor && !["Administrator", "Power User"].includes(user.role)) return "/prompt-sets";
      if (to.meta.requiresAdmin && user.role !== "Administrator") return "/quick-run";
      return true;
    } catch (error) {
      // A temporary outage does not invalidate an otherwise valid session.
      if (!(error instanceof ApiError) || error.status !== 401) return unavailable;
      clearAuthToken();
    }
  }
  return to.name === "login" || { name: "login", query: { redirect: to.fullPath } };
});

export default router;
