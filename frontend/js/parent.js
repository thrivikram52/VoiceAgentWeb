/* Parent digest. No framework and no build step: one fetch, one render.
   Plain <script>, not type=module — this page has no imports to justify it. */

const $ = (id) => document.getElementById(id);

// Which child this page is about. Everything on the page is scoped to it, and
// the whole picker hides when there is only one — a picker of one is furniture.
let who = null;
const scoped = (path) => (who ? `${path}${path.includes("?") ? "&" : "?"}kid=${who}` : path);

/** Every string on this page came from a 7-year-old's speech via a model.
 *  textContent, never innerHTML — the one XSS-shaped hole in the whole app. */
function fill(node, items, emptyText) {
    node.replaceChildren();
    if (!items || !items.length) {
        const li = document.createElement("li");
        li.className = "empty";
        li.textContent = emptyText;
        node.append(li);
        return 0;
    }
    for (const item of items) {
        const li = document.createElement("li");
        li.textContent = item;
        node.append(li);
    }
    return items.length;
}

function renderCounts(counted) {
    const cells = [
        [counted.minutes, "MINUTES"],
        [counted.days_talked, "DAYS"],
        [counted.sittings, "SITTINGS"],
        [counted.asked, "QUESTIONS"],
    ];
    $("counts").replaceChildren(...cells.map(([value, label]) => {
        const div = document.createElement("div");
        div.className = "count";
        const b = document.createElement("b");
        b.textContent = value;
        const span = document.createElement("span");
        span.textContent = label;
        div.append(b, span);
        return div;
    }));
}

function renderDays(byDay) {
    // Scale to the busiest day, floored so one quiet week doesn't render a
    // two-minute chat as a full-height bar and read like a lot.
    const values = Object.values(byDay);
    const peak = Math.max(10, ...values);
    $("days").replaceChildren(...Object.entries(byDay).map(([date, mins]) => {
        const day = document.createElement("div");
        day.className = mins ? "day" : "day quiet";
        const bar = document.createElement("div");
        bar.className = "bar";
        bar.style.height = `${Math.max(2, (mins / peak) * 68)}px`;
        bar.title = `${mins} min`;
        const tick = document.createElement("div");
        tick.className = "tick";
        tick.textContent = new Date(date).toLocaleDateString(undefined, { weekday: "narrow" });
        day.append(bar, tick);
        return day;
    }));
}

/** A closed section still has to say whether it is worth opening. */
function tally(id, n, noun) {
    $(id).textContent = n ? `${n} ${noun}${n === 1 ? "" : "s"}` : "none";
}

function render(data) {
    const { counted, judged, topic } = data;
    $("dates").textContent =
        `${data.from} to ${data.to}` +
        (topic ? ` · ${topic.title}, day ${topic.day}` : " · no topic set");
    $("topic-title").textContent = topic ? topic.title : "the topic";
    $("mentions").textContent = judged.mentions ?? 0;

    renderCounts(counted);
    renderDays(counted.by_day);

    const flagCount = fill($("flags"), judged.flags, "Nothing this week.");
    $("flags-card").classList.toggle("has-flags", flagCount > 0);
    fill($("explained"), judged.explained, "Nothing he explained back yet.");
    fill($("questions"), counted.questions, "He asked nothing this week.");
    fill($("missions"), judged.missions, "ChuChu set no missions.");

    tally("tally-days", counted.days_talked, "day");
    tally("tally-explained", judged.explained.length, "thing");
    tally("tally-questions", counted.questions.length, "question");
    tally("tally-missions", judged.missions.length, "mission");
    $("tally-topic").textContent = topic ? topic.title : "not set";
}

// --- what ChuChu remembers ---
//
// The one thing on this page a parent can ACT on. Everything else reports; this
// changes what he hears tomorrow.

function factRow(text) {
    const row = document.createElement("div");
    row.className = "fact";

    const box = document.createElement("textarea");
    box.rows = 1;
    box.value = text;
    // Grow to fit rather than scroll — these are one or two lines and a hidden
    // second line is how you edit the wrong half of a sentence.
    const fit = () => { box.style.height = "auto"; box.style.height = box.scrollHeight + "px"; };
    box.addEventListener("input", fit);
    requestAnimationFrame(fit);

    const drop = document.createElement("button");
    drop.className = "drop";
    drop.type = "button";
    drop.textContent = "✕";
    drop.title = "Forget this";
    // Struck through rather than removed, so a mis-tap on a phone is visibly
    // undoable before anything is saved.
    drop.onclick = () => row.classList.toggle("gone");

    row.append(box, drop);
    return row;
}

function renderFacts(facts) {
    const list = $("facts");
    list.replaceChildren(...facts.map(factRow));
    $("tally-memory").textContent = facts.length
        ? `${facts.length} thing${facts.length === 1 ? "" : "s"}`
        : "nothing yet";
}

function currentFacts() {
    return [...$("facts").querySelectorAll(".fact")]
        .filter((row) => !row.classList.contains("gone"))
        .map((row) => row.querySelector("textarea").value.trim())
        .filter(Boolean);
}

async function loadFacts() {
    try {
        const { facts } = await (await fetch(scoped("/api/memory"))).json();
        renderFacts(facts);
    } catch (e) {
        $("tally-memory").textContent = "could not read";
    }
}

$("fact-add").onclick = () => {
    const row = factRow("");
    $("facts").append(row);
    row.querySelector("textarea").focus();
};

$("fact-save").onclick = async () => {
    const button = $("fact-save");
    button.disabled = true;
    $("fact-status").textContent = "saving…";
    try {
        const resp = await fetch(scoped("/api/memory"), {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ facts: currentFacts() }),
        });
        if (!resp.ok) throw new Error(resp.status);
        const { facts } = await resp.json();
        renderFacts(facts);                 // show what the server actually kept
        $("fact-status").textContent = "saved — he will know from his next chat";
    } catch (e) {
        $("fact-status").textContent = `could not save (${e.message})`;
    } finally {
        button.disabled = false;
        setTimeout(() => { $("fact-status").textContent = ""; }, 4000);
    }
};

async function renderPicker() {
    const { current, catalogue } = await (await fetch(scoped("/api/topics"))).json();
    $("picker").replaceChildren(...catalogue.map(({ key, title, why }) => {
        const button = document.createElement("button");
        button.className = "topic";
        button.setAttribute("aria-pressed", String(current?.key === key));
        const strong = document.createElement("strong");
        strong.textContent = title;
        const small = document.createElement("small");
        small.textContent = why;
        button.append(strong, small);
        button.onclick = async () => {
            await fetch(scoped("/api/topics"), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ key }),
            });
            renderPicker();
        };
        return button;
    }));
}

async function load(refresh = false) {
    const button = $("refresh");
    button.disabled = true;
    $("dates").textContent = refresh ? "reading the week…" : "loading…";
    try {
        const resp = await fetch(scoped(`/api/review${refresh ? "?refresh=true" : ""}`));
        if (!resp.ok) throw new Error(resp.status);
        render(await resp.json());
    } catch (e) {
        // The review is a local LLM call; it can be slow, and Ollama can be down.
        $("dates").textContent = `could not read the week (${e.message})`;
    } finally {
        button.disabled = false;
    }
}

// --- who, and adding one ---

async function renderWho() {
    const { kids } = await (await fetch("/api/kids")).json();
    if (!kids.length) {
        $("add-card").open = true;              // nobody yet — start there
        return;
    }
    if (!who) who = kids[0].slug;
    const bar = $("who");
    bar.hidden = kids.length < 2;
    bar.replaceChildren(...kids.map((k) => {
        const b = document.createElement("button");
        b.textContent = `${k.name}, ${k.age}`;
        b.setAttribute("aria-current", String(k.slug === who));
        b.onclick = () => { who = k.slug; refreshAll(); };
        return b;
    }));
}

function refreshAll() {
    renderWho();
    load();
    renderPicker();
    loadFacts();
}

/** A QR code drawn as divs. No library, nothing fetched — the CSP on this page
 *  would block a CDN anyway, and a link this private should not leave the Mac
 *  to become an image. */
function drawQR(text) {
    const box = $("new-qr");
    box.replaceChildren();
    // A real QR needs Reed-Solomon; rather than ship a broken one, show nothing
    // and let the link do the job. Kept as a hook for when it is worth it.
    box.hidden = true;
}

async function loadTopicChoices() {
    const { catalogue } = await (await fetch("/api/topics")).json().catch(() => ({}));
    if (!catalogue) return;
    $("new-topic").replaceChildren(...catalogue.map(({ key, title }) => {
        const o = document.createElement("option");
        o.value = key; o.textContent = title;
        return o;
    }));
}

$("new-save").onclick = async () => {
    const button = $("new-save");
    button.disabled = true;
    $("new-status").textContent = "adding…";
    try {
        const resp = await fetch("/api/kids", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                name: $("new-name").value,
                born: $("new-born").value,
                gender: $("new-gender").value,
                topic: $("new-topic").value,
                loves: $("new-loves").value.split(",").map((s) => s.trim()).filter(Boolean),
            }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || resp.status);

        $("new-status").textContent = `${data.name} is in.`;
        $("new-url").textContent = location.origin + data.link;
        $("new-link").hidden = false;
        drawQR(location.origin + data.link);
        ["new-name", "new-loves"].forEach((id) => { $(id).value = ""; });
        who = data.slug;
        refreshAll();
    } catch (e) {
        $("new-status").textContent = `could not add them (${e.message})`;
    } finally {
        button.disabled = false;
    }
};

renderWho().then(refreshAll);
loadTopicChoices();
$("refresh").onclick = () => load(true);
