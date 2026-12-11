// Scenario 23: a project's app (AssistantProjectApps.md 12, step 1). Scenario 16's workspace with a Running project
// whose app, written by hand here as Mila would write it, shows five weeks of runs; the project opens on it.

import { projectsWorkspace } from './scenario-projects.js';

export const projectApp = {
    ...projectsWorkspace,
    number: 23,
    title: 'A project\'s app',
    apps: true
};
