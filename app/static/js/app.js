/*
 * app.js — shared behavior across NBAPredictor pages:
 *   - autocomplete search (GET /search?q=) with a Bootstrap-styled dropdown
 *   - a full-page loading overlay shown while a predict/compare form submits
 */

const AUTOCOMPLETE_MIN_CHARS = 2;
const AUTOCOMPLETE_DEBOUNCE_MS = 200;

function showLoadingOverlay(message) {
    const overlay = document.getElementById("loading-overlay");
    if (!overlay) return;
    const msgEl = overlay.querySelector(".loading-message");
    if (msgEl && message) msgEl.textContent = message;
    overlay.classList.add("show");
}

function hideLoadingOverlay() {
    const overlay = document.getElementById("loading-overlay");
    if (overlay) overlay.classList.remove("show");
}

/**
 * Wire up one autocomplete search input.
 *   inputEl     — the text <input>
 *   dropdownEl  — the <div> the suggestion buttons get rendered into
 *   formEl      — the enclosing <form> (submitted on selection if autoSubmit)
 *   autoSubmit  — if true, clicking/selecting a suggestion submits the form
 *                 immediately (landing + results page search: "clicking a
 *                 name navigates directly to their prediction page").
 *                 If false, selecting just fills the field (compare page,
 *                 where two fields need to be filled before submitting).
 */
function initAutocomplete(inputEl, dropdownEl, formEl, autoSubmit) {
    if (!inputEl || !dropdownEl) return;
    let debounceTimer = null;
    let activeController = null;

    function closeDropdown() {
        dropdownEl.classList.remove("show");
        dropdownEl.innerHTML = "";
    }

    function renderResults(names) {
        dropdownEl.innerHTML = "";
        if (!names.length) {
            closeDropdown();
            return;
        }
        names.forEach((name) => {
            const item = document.createElement("button");
            item.type = "button";
            item.className = "dropdown-item autocomplete-item";
            item.textContent = name;
            item.addEventListener("click", () => {
                inputEl.value = name;
                closeDropdown();
                if (autoSubmit && formEl) {
                    const message = formEl.dataset.loadingMessage || "Analyzing player...";
                    showLoadingOverlay(message);
                    formEl.submit();
                } else {
                    inputEl.dispatchEvent(new Event("autocomplete:select"));
                }
            });
            dropdownEl.appendChild(item);
        });
        dropdownEl.classList.add("show");
    }

    inputEl.addEventListener("input", () => {
        const query = inputEl.value.trim();
        clearTimeout(debounceTimer);
        if (query.length < AUTOCOMPLETE_MIN_CHARS) {
            closeDropdown();
            return;
        }
        debounceTimer = setTimeout(() => {
            if (activeController) activeController.abort();
            activeController = new AbortController();
            fetch(`/search?q=${encodeURIComponent(query)}`, { signal: activeController.signal })
                .then((res) => res.json())
                .then((data) => renderResults(data.results || []))
                .catch((err) => {
                    if (err.name !== "AbortError") closeDropdown();
                });
        }, AUTOCOMPLETE_DEBOUNCE_MS);
    });

    inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Escape") closeDropdown();
    });

    document.addEventListener("click", (e) => {
        if (!inputEl.contains(e.target) && !dropdownEl.contains(e.target)) {
            closeDropdown();
        }
    });
}

document.addEventListener("DOMContentLoaded", () => {
    // Any <input data-autocomplete> auto-wires against the
    // .autocomplete-dropdown inside its nearest .autocomplete-field
    // wrapper and its enclosing <form>. Using .closest() here (rather
    // than inputEl.parentElement) so this still finds the dropdown even
    // when the input is nested inside an extra wrapper like
    // .input-group (landing + results page search bars).
    document.querySelectorAll("[data-autocomplete]").forEach((inputEl) => {
        const fieldEl = inputEl.closest(".autocomplete-field") || inputEl.parentElement;
        const dropdownEl = fieldEl.querySelector(".autocomplete-dropdown");
        const formEl = inputEl.closest("form");
        const autoSubmit = inputEl.dataset.autocomplete !== "no-submit";
        initAutocomplete(inputEl, dropdownEl, formEl, autoSubmit);
    });

    // Any <form data-loading-overlay> shows the loading overlay on submit
    // (e.g. the main search form, example-player chips, comparable-player
    // quick links, and the compare form).
    document.querySelectorAll("form[data-loading-overlay]").forEach((form) => {
        form.addEventListener("submit", () => {
            showLoadingOverlay(form.dataset.loadingMessage);
        });
    });

    initFunFactsRotator();
    initGuessWhoGame();
});

const FUN_FACTS_INTERVAL_MS = 5000;

/** Cross-fades through the "Did You Know?" side panel's facts every 5s. */
function initFunFactsRotator() {
    const facts = document.querySelectorAll(".side-panel-fact");
    if (facts.length < 2) return; // nothing to rotate

    let index = Array.from(facts).findIndex((el) => el.classList.contains("active"));
    if (index < 0) index = 0;

    setInterval(() => {
        facts[index].classList.remove("active");
        index = (index + 1) % facts.length;
        facts[index].classList.add("active");
    }, FUN_FACTS_INTERVAL_MS);
}

/**
 * "Guess Who?" mystery-player game: type the player's name from their
 * PPG/RPG/APG (plus optional team/position hints) and submit. Correct
 * guesses score a point and extend a streak; wrong guesses reset both
 * and reveal the answer. Players already seen this session are tracked
 * client-side and excluded from future rounds via /random-star-player's
 * ?exclude= param.
 */
function initGuessWhoGame() {
    const submitBtn = document.getElementById("guessWhoSubmit");
    const inputEl = document.getElementById("guessWhoInput");
    const nameEl = document.getElementById("guessWhoAnswerName");
    if (!submitBtn || !inputEl || !nameEl) return;

    const teamEl = document.getElementById("guessWhoAnswerTeam");
    const positionEl = document.getElementById("guessWhoAnswerPosition");
    const ptsEl = document.getElementById("guessWhoPts");
    const rebEl = document.getElementById("guessWhoReb");
    const astEl = document.getElementById("guessWhoAst");
    const scoreEl = document.getElementById("guessWhoScore");
    const streakEl = document.getElementById("guessWhoStreak");
    const hintTextEl = document.getElementById("guessWhoHintText");
    const hintCountEl = document.getElementById("guessWhoHintCount");
    const hintTeamBtn = document.getElementById("guessWhoHintTeam");
    const hintPositionBtn = document.getElementById("guessWhoHintPosition");
    const feedbackEl = document.getElementById("guessWhoFeedback");
    const cardEl = submitBtn.closest(".side-panel-card");

    let score = 0;
    let streak = 0;
    let hintsUsed = 0;
    let usedNames = [];
    let current = null;
    let locked = false;

    function updateScoreUI() {
        scoreEl.textContent = `Score: ${score}`;
        streakEl.textContent = `\u{1F525} ${streak} in a row`;
    }

    function setInputsDisabled(disabled) {
        inputEl.disabled = disabled;
        submitBtn.disabled = disabled;
        hintTeamBtn.disabled = disabled;
        hintPositionBtn.disabled = disabled;
    }

    function setCurrent(player) {
        current = player;
        hintsUsed = 0;
        ptsEl.textContent = player.pts;
        rebEl.textContent = player.reb;
        astEl.textContent = player.ast;
        hintTextEl.innerHTML = "&nbsp;";
        hintCountEl.textContent = "Hints used: 0";
        feedbackEl.innerHTML = "&nbsp;";
        feedbackEl.className = "guess-who-feedback small mb-2";
        inputEl.value = "";
        locked = false;
        setInputsDisabled(false);
        inputEl.focus();
    }

    function loadNext() {
        const params = new URLSearchParams();
        if (usedNames.length) params.set("exclude", usedNames.join("|"));
        fetch(`/random-star-player?${params.toString()}`)
            .then((res) => res.json())
            .then(setCurrent);
    }

    function submitGuess() {
        if (locked || !current) return;
        const guess = inputEl.value.trim().toLowerCase();
        if (!guess) return;

        locked = true;
        setInputsDisabled(true);
        const correct = guess === current.name.trim().toLowerCase();
        usedNames.push(current.name);

        if (correct) {
            score += 1;
            streak += 1;
            feedbackEl.textContent = `Correct! It was ${current.name}.`;
            feedbackEl.className = "guess-who-feedback small mb-2 correct";
            cardEl.classList.add("flash-correct");
            updateScoreUI();
            setTimeout(() => {
                cardEl.classList.remove("flash-correct");
                loadNext();
            }, 900);
        } else {
            score = 0;
            streak = 0;
            feedbackEl.textContent = `Not quite — it was ${current.name}.`;
            feedbackEl.className = "guess-who-feedback small mb-2 incorrect";
            cardEl.classList.add("flash-incorrect");
            updateScoreUI();
            setTimeout(() => {
                cardEl.classList.remove("flash-incorrect");
                loadNext();
            }, 2000);
        }
    }

    function useHint(kind) {
        if (!current || locked) return;
        hintsUsed += 1;
        hintCountEl.textContent = `Hints used: ${hintsUsed}`;
        if (kind === "team") {
            hintTextEl.textContent = `Team: ${current.team}`;
            hintTeamBtn.disabled = true;
        } else {
            hintTextEl.textContent = `Position: ${current.position}`;
            hintPositionBtn.disabled = true;
        }
    }

    submitBtn.addEventListener("click", submitGuess);
    inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            e.preventDefault();
            submitGuess();
        }
    });
    hintTeamBtn.addEventListener("click", () => useHint("team"));
    hintPositionBtn.addEventListener("click", () => useHint("position"));

    // Seed state from the server-rendered first player so the game is
    // playable immediately without an extra round trip.
    setCurrent({
        name: nameEl.value,
        team: teamEl.value,
        position: positionEl.value,
        pts: ptsEl.textContent,
        reb: rebEl.textContent,
        ast: astEl.textContent,
    });
    updateScoreUI();
}

// Guards against the overlay staying visible if the user navigates back
// (bfcache) to a page mid-"loading".
window.addEventListener("pageshow", hideLoadingOverlay);
