<script setup lang="ts">
import type { RcaRawCorrelationReport } from "../types/api";

const props = defineProps<{
  report: RcaRawCorrelationReport;
  citationLabels?: Record<string, string>;
}>();
const citation = (reference: string) => props.citationLabels?.[reference] ?? reference;
</script>

<template>
  <section class="raw-validation" aria-label="Raw-log validation scope">
    <h4>Identifier validation</h4>
    <p v-if="report.validation_scope?.identifier_checks === 'PASSED'">
      Passed · {{ report.validation_scope.validated_chain_count }} accepted
      {{ report.validation_scope.validated_chain_count === 1 ? 'chain' : 'chains' }}.
    </p>
    <template v-else-if="report.validation_scope?.identifier_checks === 'NO_VALID_CHAIN'">
      <p>No valid chain was produced.</p>
      <p>This does not establish that matching records are absent.</p>
    </template>
    <p v-else-if="report.validation_scope">Identifier checks were not evaluated.</p>
    <p v-else>Validation scope was not recorded for this saved report.</p>
    <p>Checks cover identifiers and event ordering. AI interpretations and limitation claims are not independently verified.</p>
    <p v-if="report.validation_issues?.length" class="validation-warning">
      The saved result contains rejected components. Review validation issues below.
    </p>
    <p v-else-if="report.correction?.initial_validation_issues?.length" class="validation-warning">
      The initial response contained rejected components. Review correction details below.
    </p>
    <details v-if="report.correlations?.length">
      <summary>Saved identifier chains · {{ report.correlations.length }}</summary>
      <article v-for="(chain, index) in report.correlations" :key="index" class="chain">
        <p><strong>Identifier:</strong> <code>{{ chain.identifier_value }}</code></p>
        <ul><li v-for="(event, n) in chain.events" :key="n">{{ citation(event.reference) }} · <code>{{ event.identifier_path }}</code></li></ul>
        <p><strong>AI interpretation — not independently verified:</strong> {{ chain.interpretation }}</p>
        <template v-if="chain.uncertainties?.length">
          <p><strong>Reported uncertainties</strong></p>
          <ul><li v-for="(item, n) in chain.uncertainties" :key="n">{{ item }}</li></ul>
        </template>
      </article>
    </details>
    <details v-if="report.correlation_limitations?.length">
      <summary>Reported limitations — AI statements are unverified</summary>
      <p>Accepting the structure of a statement does not establish its factual correctness. Use original records and server coverage counts to assess it.</p>
      <ul><li v-for="(item, n) in report.correlation_limitations" :key="n">{{ item }}</li></ul>
    </details>
    <details v-if="report.validation_issues?.length">
      <summary>Validation issues · {{ report.validation_issues.length }}</summary>
      <ul><li v-for="(issue, n) in report.validation_issues" :key="n"><code>{{ issue.location }}</code>: {{ issue.error }}</li></ul>
    </details>
    <details v-if="report.correction">
      <summary>Correction · {{ report.correction.status.replaceAll('_', ' ') }}</summary>
      <p>Attempts: {{ report.correction.attempts }}</p>
      <p v-if="report.correction.reason">{{ report.correction.reason }}</p>
      <p v-if="report.correction.validated_chain_count != null">Accepted correction chains: {{ report.correction.validated_chain_count }}</p>
      <template v-if="report.correction.initial_validation_issues?.length">
        <h5>Initial validation issues</h5>
        <ul><li v-for="(issue, n) in report.correction.initial_validation_issues" :key="n"><code>{{ issue.location }}</code>: {{ issue.error }}</li></ul>
      </template>
      <template v-if="report.correction.validation_issues?.length">
        <h5>Correction validation issues</h5>
        <ul><li v-for="(issue, n) in report.correction.validation_issues" :key="n"><code>{{ issue.location }}</code>: {{ issue.error }}</li></ul>
      </template>
    </details>
  </section>
</template>

<style scoped>
.raw-validation { margin: .75rem 0; }
.raw-validation details { margin: .5rem 0; }
.validation-warning { border-left: 3px solid #d6a447; padding-left: .75rem; }
.chain { border-top: 1px solid #31434d; margin-top: .5rem; }
</style>
