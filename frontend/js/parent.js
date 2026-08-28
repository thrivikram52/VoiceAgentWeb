/* Parent digest. No framework and no build step: one fetch, one render.
   Plain <script>, not type=module — this page has no imports to justify it. */

const $ = (id) => document.getElementById(id);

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

async function renderPicker() {
    const { current, catalogue } = await (await fetch("/api/topics")).json();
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
            await fetch("/api/topics", {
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
        const resp = await fetch(`/api/review${refresh ? "?refresh=true" : ""}`);
        if (!resp.ok) throw new Error(resp.status);
        render(await resp.json());
    } catch (e) {
        // The review is a local LLM call; it can be slow, and Ollama can be down.
        $("dates").textContent = `could not read the week (${e.message})`;
    } finally {
        button.disabled = false;
    }
}

$("refresh").onclick = () => load(true);
load();
renderPicker();
