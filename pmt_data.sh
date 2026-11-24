#!/usr/bin/env bash
set -euo pipefail

# Salva questo script nella cartella che contiene configs/.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export TZ=Europe/Rome

config="configs/config_scope_test.yaml"
base="/media/lyno/Data/data/test10_nov26"
run=127
n_runs=10

daq_bin=$(command -v daq-scope) || {
    echo "ERRORE: daq-scope non trovato; attiva prima il suo ambiente." >&2
    exit 1
}
[[ -r "$config" ]] || { echo "Config non leggibile: $config" >&2; exit 1; }
[[ -d "$base" ]] || { echo "Directory dati non disponibile: $base" >&2; exit 1; }

# Sei acquisizioni: run subito, poi una ogni 12 ore effettive.
# Gli istanti sono calcolati in secondi Unix: il cambio d'ora non li altera.
inizio=$(date +%s)
intervallo=$((12 * 3600))

for ((i = 0; i < $n_runs; i++)); do
    target=$((inizio + i * intervallo))
    partenza=$(date -d "@$target" '+%F %T %Z')
    attesa=$((target - $(date +%s)))

    # Non recuperare in rapida successione eventuali partenze perse.
    if (( i > 0 && attesa < -60 )); then
        echo "ERRORE: partenza gia passata ($partenza); interrompo." >&2
        exit 1
    fi

    if (( attesa > 0 )); then
        echo "Prossima acquisizione: r$run, $partenza ($attesa secondi di attesa)"
        sleep "$attesa"
    fi

    run_dir="$base/r$run"
    mkdir -p -- "$run_dir"
    echo "[$(date '+%F %T %Z')] Avvio r$run"

    # Niente &: attende la fine della DAQ, poi calcola la prossima attesa.
    # noclobber impedisce di sovrascrivere un daq.out gia esistente.
    if (set -o noclobber
        "$daq_bin" -a dig2://caendgtz-usb-66154 \
            -c "$config" -o "$run_dir/pmt1400_thr1200" -d 3600 \
            > "$run_dir/daq.out" 2>&1
    ); then
        echo "[$(date '+%F %T %Z')] Terminata r$run"
    else
        echo "ERRORE in r$run: controlla $run_dir/daq.out; interrompo." >&2
        exit 1
    fi

    run=$((run + 1))
done

echo "Acquisizioni completate."
