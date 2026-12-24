<script setup lang="ts">
import { ref } from "vue";
import { useRoute, useRouter } from "vue-router";

const route = useRoute();
const router = useRouter();
const checking = ref(false);
const failed = ref(false);

async function retry() {
  if (checking.value) return;
  checking.value = true;
  failed.value = false;
  try {
    const path = route.query.redirect;
    const destination = typeof path === "string" && /^\/(?![\/\\])/.test(path)
      && router.resolve(path).matched.length && router.resolve(path).name !== "api-unavailable"
      ? path : "/quick-run";
    // The normal route guard rechecks the API and session before showing any page.
    await router.replace(destination);
  } finally {
    checking.value = false;
    failed.value = router.currentRoute.value.name === "api-unavailable";
  }
}
</script>

<template>
  <main class="outage">
    <section aria-labelledby="outage-title">
      <img src="/loghawk_logo.jpg" alt="LogHawk" />
      <h1 id="outage-title">LogHawk API is unavailable</h1>
      <p>We couldn’t check your sign-in status. Check that the API server has started, then try again.</p>
      <button type="button" :disabled="checking" @click="retry">
        {{ checking ? "Checking connection…" : "Retry Connection" }}
      </button>
      <p role="status">{{ failed ? "Still unable to reach the API. Check the server log for startup errors." : "" }}</p>
      <details>
        <summary>Where to check the API log</summary>
        <p>On Linux or WSL, open <code>~/.loghawk/logs/webui-api.log</code>.
          On Windows, check the API startup output in the launcher.</p>
      </details>
    </section>
  </main>
</template>

<style scoped>
.outage { min-height: 100vh; display: grid; place-items: center; padding: 1.25rem; }
section { width: min(100%, 33rem); padding: clamp(1.25rem, 5vw, 2.5rem); background: #16232c;
  border: 1px solid #42616f; border-top: 4px solid #e1b559; border-radius: 12px; }
img { max-width: 10rem; max-height: 4rem; }
h1 { margin: 1.35rem 0 .7rem; font-size: clamp(1.45rem, 4vw, 1.9rem); }
p { color: #bed0da; line-height: 1.55; margin: .6rem 0 1.25rem; }
button { border: 1px solid #579dff; background: #135bb2; color: white; padding: .7rem 1.1rem;
  border-radius: 7px; font-weight: 650; cursor: pointer; }
button:disabled { opacity: .75; cursor: wait; }
button:hover:not(:disabled) { background: #1769cb; }
[role="status"] { color: #ffda8c; font-size: .92rem; }
summary { color: #89dbd3; cursor: pointer; }
code { overflow-wrap: anywhere; }
</style>
