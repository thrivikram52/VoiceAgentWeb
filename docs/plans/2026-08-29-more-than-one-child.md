# Plan — more than one child

*2026-08-29. Not built. This is the shape it should take when it is.*

Today CURIO is one child's app. His name is in twelve prompt files and fourteen
places in the code, and all seven state files sit in the repo root as singletons.
None of that is accidental — it was the right call for one child — but it is all
that stands between here and a household of them.

---

## 1. The one decision everything else follows from

**The token is the identity.** A child never picks a profile, never logs in,
never sees a name. He taps the icon on *his* phone and the URL he arrived on says
who he is.

```
kids.json
{
  "ddefd194a9e4aa6ac599e7c3": {"slug": "thrinetra", "name": "Thrinetra",
                               "age": 7, "they": "he", "them": "him", "their": "his"},
  "7c1f...":                  {"slug": "meera",     "name": "Meera",
                               "age": 5, "they": "she", "them": "her", "their": "her"}
}
```

Rejected alternatives, and why:

- **A "who are you?" screen.** A 7-year-old picking a profile is a 7-year-old
  picking the wrong profile, and a sibling picking his brother's on purpose.
  The whole product is built so he never has to read anything; a name picker
  would be the first thing he ever had to.
- **One household token plus a name field.** Same problem, and it puts the
  isolation boundary inside the app instead of at the door.
- **Device fingerprinting.** Fragile, and two children share a tablet.

The token already gates the WebSocket and the digest. Making it *mean* something
costs one dictionary lookup and inherits the isolation for free.

---

## 2. State: a directory per child

```
kids/
  thrinetra/
    memory.json  topic.json  dimensions.json
    curiosity.json  stories.json  playtime.json
    transcripts/2026-08-29.jsonl
  meera/
    …the same seven…
```

**Shared, never copied:** the prompts, the 100 curiosity questions, the 18
stories, the models. Content is content; only *what has happened to this child*
is per-child.

Isolation is then a filesystem fact rather than a query filter, which is the
strongest form it can take — there is no `WHERE kid_id =` to forget.

---

## 3. Code: thread a `Kid` through, do not hide it

```python
@dataclass(frozen=True)
class Kid:
    slug: str
    name: str
    age: int
    they: str; them: str; their: str

    def path(self, filename: str) -> pathlib.Path:
        return KIDS_ROOT / self.slug / filename
```

Every state function grows a first argument:

| Today | Becomes |
|---|---|
| `topic.current()` | `topic.current(kid)` |
| `story.pick(topic_key)` | `story.pick(kid, topic_key)` |
| `curiosity.pick(topic_key)` | `curiosity.pick(kid, topic_key)` |
| `breaks.tick(config)` | `breaks.tick(kid, config)` |
| `dimensions.next_one()` | `dimensions.next_one(kid)` |
| `memory.load_facts(path)` | `memory.load_facts(kid)` |

About fifteen signatures. Mechanical, tedious, and **explicit on purpose**: the
tempting alternative is a context variable or a thread-local so nothing has to
change, and that is exactly how one child ends up hearing another child's
memories on a bad interleaving. If a function touches per-child state, its
signature should say so.

`SessionManager` already exists per connection, so it holds the `Kid` and passes
it down. That part is nearly free.

---

## 4. Prompts: the name becomes a placeholder

Twelve of the fourteen prompt files say "Thrinetra". They become `{child}`, and
the pronouns become `{they}` / `{them}/` / `{their}` — a generic product has
girls in it, and "he" hard-coded eleven times is not something to discover later.

```
You are ChuChu, a clever, warm 7-year-old palm squirrel talking out loud to
your best friend {child}, who is {age}.
```

`prompts.get()` already raises on an unfilled placeholder, so a forgotten one
fails loudly at the call site rather than reaching a child as `{child}`.

**Age is not decoration.** A 5-year-old and an 8-year-old need different sentence
lengths, different pause windows and different stories; see §8.

---

## 5. Auth: split the parent token from the child tokens

Right now one token opens both the app and the digest. With more than one child
that becomes wrong in two directions: a child's token would open his sibling's
digest, and a parent needs one URL for all of them.

- **One token per child** → their app only.
- **One parent token** → `/parent`, with a child selector, and no access to `/ws`.

That is a security improvement even for one child, and it is the natural moment
to rotate the token that has been in the git history since day one.

---

## 6. The digest, per child

`/parent` lists the children; `/parent/<slug>` is the week for one. The review
cache keys on `(slug, date)` rather than date. The topic picker and the memory
editor both become per-child — which is the point, because "what ChuChu
remembers" is the most child-specific thing in the system.

---

## 7. Migration

One script, run once, no downtime worth the name:

1. `mkdir -p kids/thrinetra/transcripts`
2. `git mv` the seven state files into it.
3. Write `kids.json` with the existing token.
4. Everything else is code.

His history is preserved exactly. Nothing is regenerated, nothing is lost.

---

## 8. What multi-child forces you to decide

These are product questions, not engineering ones, and they are the real content
of this plan.

**Age.** The one thing pinned to 5–8 today is *content*, not architecture. A
second child two years younger needs shorter replies (`max_sentences`), a longer
pause window, simpler questions and easier stories. All of it is already config
and data, so `Kid.age` can select — but somebody has to write the easier tier.

**Does ChuChu know them both?** Two answers, and it is a real fork:

- **Separate friends.** Each child's ChuChu knows only them. Simplest, safest,
  and slightly untrue to how a friend works.
- **One ChuChu who knows the family.** He can say "your sister told me about the
  frog!" — delightful, and a genuine leak surface. A child telling ChuChu a
  secret has not consented to his brother hearing it.

I would start with **separate**, and add a tiny explicitly-shared space later if
it is wanted — facts a parent has ticked as shareable, never automatic.

**Rivalry.** Two children, one digest, and numbers side by side is a comparison
whether or not it is meant as one. The digest should show one child at a time by
default and never rank them.

---

## 9. The honest limit

One Mac. STT and TTS both hold locks because the underlying libraries are not
thread-safe, so **two children talking at the same moment serialise** — the
second waits for the first's sentence to finish synthesising, a second or two.
Fine for siblings who mostly play at different times; not fine as a service.

Beyond about three children, or any real concurrency, this stops being a
household app and needs a queue, or a second machine, or hosted inference. That
is a different product and it should be entered deliberately, not by drifting.

---

## 10. Order, and cost

| | Step | Rough size |
|---|---|---|
| 1 | `Kid`, `kids.json`, token lookup | small |
| 2 | Migration script, `kids/thrinetra/` | small |
| 3 | Thread `Kid` through the state modules | ~15 signatures, mechanical |
| 4 | `{child}` and pronouns in the prompts | 12 files, find and replace |
| 5 | Split parent and child tokens | small, and overdue |
| 6 | Per-child digest and selector | medium |
| 7 | **A test that one child cannot see another's memory** | small, and the point |

Step 7 is not last because it is least important. It is last because it is the
one that proves the other six.

---

## 11. What I would not do

**Do not add a database.** Seven small JSON files per child is a directory
listing, not a scaling problem. The property that a parent can open any of it in
a text editor and delete a wrong fact is worth more than any query.

**Do not build accounts, roles or a signup flow.** This is a house, not a SaaS.
The moment there is a login screen, the thing that makes it good — a 7-year-old
tapping one icon and being known — is gone.
