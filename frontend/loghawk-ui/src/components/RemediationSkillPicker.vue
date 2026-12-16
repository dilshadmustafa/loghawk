<script setup lang="ts">
import SkillPicker from "./SkillPicker.vue";
import type { SelectedSkill } from "../types/api";
defineProps<{ modelValue: SelectedSkill[] | null; maximum: number; disabled?: boolean; legacyNames?: string[] }>();
const emit = defineEmits<{ "update:modelValue": [value: SelectedSkill[]]; busy: [value: boolean] }>();
</script>

<template>
  <SkillPicker :model-value="modelValue" category="remediation" title="Remediation skills"
    :maximum="maximum" :disabled="disabled" :legacy-names="legacyNames"
    @update:model-value="emit('update:modelValue', $event)" @busy="emit('busy', $event)" />
</template>
