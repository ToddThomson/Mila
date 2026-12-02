# Mila Assistant's menu

**Status:** design, round 1 (2026-11-29). **Decided** (Todd, 2026-11-29, after walk 17): the window has a menu at
its top, on Windows in the window's own title bar and on macOS the system's standard menu bar, holding File, Edit,
View and Help. **Built on Windows** (phase 1, section 8); macOS and Linux not yet.

The menu is where every command the window has can be found and read, with its key. Today they are spread over the
sidebar's head and foot, the bar over the pane, views' own *...* menus and keys nobody is shown. Walk 17 also found the
sidebar's *Projects* about to be replaced by the Project Explorer (`AssistantProjects.md` 4), which leaves the question
of how a person moves between projects, chats and activity, which this round leaves to that discussion.

## 1. Where it is, on each platform

| Platform | Where | Drawn by | Window controls |
|---|---|---|---|
| Windows | A menu bar in the window's title bar, its top border | The page | The system's, over the page (Window Controls Overlay) |
| macOS | The system's menu bar | The system, from the page's definition | The window's own title bar and traffic lights, as today |
| Linux | Proposed: as on Windows, in the window's title bar | The page | Electron's, over the page |

Linux has the same menu with the same items, as every feature has on every platform. Its mechanism is proposed as
Windows' because Electron gives both the same one.

## 2. The mechanism

*Read from Electron's documentation on 2026-11-29 (`tutorial/custom-title-bar`, `api/structures/base-window-options`,
`tutorial/custom-window-interactions`, `tutorial/application-menu`); the window is on Electron 44.9.3.*

- **Windows and Linux.** The window is made with `titleBarStyle: 'hidden'` and `titleBarOverlay`, which hides the
  system's title bar and draws its minimize, maximize and close buttons over the page, in `color`, `symbolColor` and
  `height` the window gives and changes with `setTitleBarOverlay` when the theme does. The page draws the title bar's
  row: Mila's mark, the menu bar, and the rest of the row as the window's drag area (`app-region: drag`, the menus
  `no-drag`), kept clear of the buttons by `env(titlebar-area-x)`, `env(titlebar-area-width)` and
  `env(titlebar-area-height)`. Electron's own application menu is drawn below a title bar on Windows and Linux, not in
  it, so a menu in the title bar is the page's. The docs warn that a drag area may show the system's window menu on a
  right click, and that a custom context menu must never be used there; the row has none.
- **macOS.** `Menu.setApplicationMenu`, built by the window from the definition the page sends (section 3). The window
  keeps its standard title bar.
- **What the docs do not settle:** whether Windows 11's snap layouts open from the overlay's maximize button, and how
  the overlay looks on Linux under X11 and under Wayland, where Electron draws the buttons itself. A development run's
  Electron menu is now only its developer keys with no bar (section 8).

## 3. One definition, two ways of drawing it

The menu is defined once, in the page (`Ui/menu.js`): each menu and item has an id, its words, its access key, its
key (`Ctrl+N`), and from the state whether it is enabled or checked. On Windows and Linux the page draws it. On macOS the page sends it to the window as `menu.set`, again
whenever what it shows changes; the window builds the native menu from it, and a choice comes back to the page as
`menu.chosen` with the item's id, the page doing what the item does, as a click on its button does today. The window
builds only ids, words and keys from `menu.set`: the commands are the page's own.

**Edit works on what the person was typing.** A menu drawn by the page takes focus from the field it is about, so
*Cut*, *Copy*, *Paste*, *Undo*, *Redo* and *Select All* return focus to that field first and then ask the window to do
them (`edit.do` with the role), which does them as Chromium's own (`webContents.copy()` and the rest). On macOS they
are the native menu's roles, which already work so.

| Message | Direction | Fields |
|---|---|---|
| `menu.set` | page to window (macOS) | `menus`: each `id`, `label`, `items` (each `id`, `label`, `key`, `enabled`, `checked`, `items` for a submenu, or `separator`) |
| `menu.chosen` | window to page (macOS) | `id` |
| `edit.do` | page to window (Windows, Linux) | `role`: `undo`, `redo`, `cut`, `copy`, `paste`, `selectAll` |
| `view.zoom` | page to window | `step`: `in`, `out`, `reset` |
| `window.full_screen` | page to window | none: full screen on or off |
| `window.frame` | window to page, when the page is ready | `title_bar`: `page` where the page draws it, `system` elsewhere |

## 4. Keys and reading it without a mouse (Windows and Linux)

The page's menu behaves as the system's does on Windows, so a person who knows one knows it:

- `Alt` alone, or `F10`, moves to the menu bar; `Alt` with a menu's access key opens it, the keys underlined while
  `Alt` is held. Arrows move between menus and items, `Home` and `End` to the ends, `Enter` or `Space` choose, a letter
  moves to the item it starts, `Escape` closes a menu and then leaves the bar, returning to where the person was.
- With a menu open, moving the pointer over another menu opens it.
- Each item shows its key at its right. A disabled item is shown dimmed and said to be unavailable.
- Roles `menubar`, `menu`, `menuitem`, `menuitemcheckbox` and `separator`, with `aria-haspopup`, `aria-expanded`,
  `aria-checked` and `aria-disabled`, so a screen reader reads it as a menu.
- In Windows' high contrast, the system's colours.

## 5. The menus

*As built on Windows, 2026-11-29* (Todd: "We are only adding a Top Menu that is part of the window top border chrome.
( File, Edit, View, Help )"). Keys are written for Windows; on macOS `Ctrl` is `Command`. `Ui/menu.js` holds them.

- **File:** New Chat `Ctrl+N`; New Project... (Mila is asked for one, as the sidebar's *New project* does); Settings...
  `Ctrl+,`; Exit `Alt+F4`.
- **Edit:** Undo `Ctrl+Z`; Redo `Ctrl+Y`; Cut, Copy, Paste, Select All; Search... `Ctrl+K`.
- **View:** Sidebar `Ctrl+B` and Project `Ctrl+Shift+E` (named Files until 2026-11-30), each checked while it shows,
  Project unavailable outside a project; Zoom In `Ctrl+=`, Zoom Out `Ctrl+-`, Actual Size `Ctrl+0`; Full Screen `F11`. The zoom and full screen keys
  are new to a packaged window, which had no menu to carry them; the page reads them where it draws the menu.
- **Help:** About Mila Assistant; Mila's License.
- **On macOS** (phase 2): the application menu (About, Settings, Services, Hide, Quit) and Window, as the platform has.

**While the first-run setup shows**, File holding only Exit, and Edit, as a setup assistant's menus are
(`AssistantOnboarding.md` 4.1).

Nothing here is new capability: each item does what a button, a key or a view's menu already does. *Go* (the places
the sidebar opens) is not in this round; where a person moves between projects, chats and activity is still to be
discussed with the explorer replacing the sidebar's *Projects*.

## 6. What it changes in the window

- **Windows and Linux:** a row about 36 px high across the whole window, above both dock sites and the pane, holding
  Mila's mark, the menus and the drag area, and the system's buttons at its right. The bar over the pane, with where
  the person is and the model's ring, stays below it. A narrow window keeps the row; the window's least width, 760
  px, holds the four menus.
- **macOS:** nothing in the window changes; the menus appear in the menu bar once the setup is done.
- **The sidebar's head** (Workspace, Projects, Chats, Activity, Search, Settings) and its foot (the person, About)
  stay where they are in this round. *Revised 2026-11-30 (Todd's walk 20):* *New project* and *Settings* left the
  sidebar for File's *New Project...* and *Settings...* (`AssistantInterface.md` 4.1), and View's *Files* is named
  *Project*, as the explorer's head now is. **On macOS and Linux, where the menu is not built,** Settings is reached by
  Command+, or Ctrl+, and a project made from *All projects* or by asking Mila, with no button in the sidebar for
  either, until phases 2 and 3 give those platforms the menu.

## 7. How it is tested

- **The page:** the definition from the state (what is enabled and checked, the projects submenu, the setup's two
  menus) and the keyboard's behaviour, in `node --test`, without a window.
- **The window:** `menu.set` to Electron's menu template as a function of its own, tested without Electron.
- **On each platform:** walked in the window on Windows and macOS. On Linux the page and the window's tests run, and
  the window itself is unverified, since WSL runs no desktop.

## 8. As built on Windows, 2026-11-29 (`0.21.0-dev+173`)

- **The window** (`Window/src/main.js`): `titleBarStyle: 'hidden'` and `titleBarOverlay` on Windows, 36 px, in the
  page's `--surface` and `--fg`, changed with `setTitleBarOverlay` when the system's theme does; `window.frame` tells
  the page it draws the title bar; `edit.do`, `view.zoom` (half a Chromium level a step, from -3 to 4) and
  `window.full_screen` are done by the window. A development run keeps only Reload, Force Reload and Developer Tools as
  a hidden menu, so `Alt` is the page's.
- **The page:** `Ui/menu.js`, the definition, and `Ui/views/menu-bar.js`, the bar: Mila's mark, the menus, the
  window's name centred in the drag area. Its classes are `title-menu-*`, apart from the views' own *...* menus.
- **Checked:** the definition by `tests/menu.test.js` (access keys unique per menu, the setup's two menus, View's
  checks); the bar in the running window over Chromium's debugging port (`D:\Claude\menu\drive.mjs`, 12 of 12: Alt
  into the bar and out, arrows across and down, Escape twice, Alt+H then a letter, File then Settings, a click that
  keeps the field's focus, a click elsewhere), and the window captured from the screen with the system's buttons.
- **Not checked:** Windows 11's snap layouts from the overlay's maximize button, high contrast, and a screen reader.
- **Not built:** macOS (phase 2) and Linux (phase 3). The menu is not done while either is missing.

## 9. Phases

1. **Windows:** the hidden title bar and overlay, the page's title-bar row, the menu definition and its drawing, the
   keyboard of section 4, `edit.do`. *Built 2026-11-29* (section 8).
2. **macOS:** `menu.set` and the native menu from the same definition; the setup's menus from it in place of
   `buildMenu`'s.
3. **Linux:** the same as Windows, built and its tests run in WSL; the window unverified there.

A phase is not done while another platform's is missing; all three land before the menu is described as built.

## 10. Launching on a chat or a project

**Decided** (Todd, 2026-12-01): "What should Mila open with when not started with a specific chat or project. I think
it should be the Workspace", and "The user will be able to right click the Mila Assistant icon and select a chat or a
project". So a plain launch opens the Workspace, the setup's unfinished chat included (`AssistantOnboarding.md` 4.4),
or the last project where Settings says so; a launch from the icon's menu opens what it names. Windows and macOS are
built now, Linux after them (Todd: "linux can wait"), and the feature is not done while Linux is missing.

- **What is listed:** File's *Open Recent*'s own list, which the page sends the window as `launch.recents`
  (`projects`, `chats`, each `{id, name}`) whenever it changes, never during the setup nor before the session has listed
  both: the five most recent projects, and the five most recent chats, a chat being a session in no project (since
  2026-12-01 File's list holds no project's sessions either). File shows each group under its heading, *Projects* and
  *Chats*, each name as written with no number and no access key (Todd, 2026-12-01: "Chats and projects need to be
  separated. The numbers from Files is poor"); a heading is passed over by the arrows and letters.
- **Windows:** the taskbar's jump list, two custom categories, *Projects* and *Chats*, each item a task that starts
  Mila with `--open=project:<id>` or `--open=chat:<id>`. An item the person removed is left out until the list is next
  set, as Windows requires (`app.getJumpListSettings`). The packaged window takes the installer's AppUserModelID
  (`me.toddt.mila`) so the list belongs to the pinned icon; a Store package keeps its own.
- **macOS:** the Dock's menu (`app.dock.setMenu`), the same two lists under disabled headings, each item opening its
  chat or project in the running window.
- **Linux:** not built. A `.desktop` file's actions are fixed, so a launcher there cannot list recent chats; the shared
  design may need another way in for it.
- **One Mila at a time:** a second launch hands its arguments to the running one (`requestSingleInstanceLock`,
  `second-instance`) and quits, so no second session loads a second model; the window comes forward on what it named.
  Before this, a second launch started a second session.
- **Opening:** the window holds the target until the page is ready and the session's `conversations.list` has reached
  it, then sends `launch.open` (`kind`, `id`); the page opens the project's page or the chat, and opens nothing for one
  no longer stored or while the setup shows. An `--open` value that is not a store identifier names nothing.
- **Not known from Electron's documents** (read 2026-12-01): whether the jump list shows while Mila is not running, and
  whether the Dock's menu does. Both are checked on the machines (section 10's phase entry says what was).
- **Phase entry:** *Built on Windows 2026-12-01 (`0.21.0-dev+177`)*; macOS written, not yet run on the Mac; Linux not
  built.
