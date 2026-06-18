"""
=============================================================
  GOMOKU 15x15 — UAS Desain dan Analisa Algoritma
  Algoritma  : NegaScout (Principal Variation Search)
               vs Alpha-Beta Pruning + Transposition Table
  Bahasa     : Python 3.x
  Kelompok   : TI4AR
=============================================================
"""

import time
import math
import random
from collections import defaultdict

# ─────────────────────────────────────────────
#  KONSTANTA
# ─────────────────────────────────────────────
BOARD_SIZE   = 15
EMPTY        = 0
BLACK        = 1   # X  (Pemain 1 / AI pertama)
WHITE        = 2   # O  (Pemain 2 / AI kedua)
WIN_LENGTH   = 5

# Batas kandidat dan radius pencarian
CANDIDATE_RADIUS = 1   # Hanya tetangga langsung
TOP_K_CANDIDATES = 20  # Maksimal kandidat yang dievaluasi penuh

# Nilai terminal
INF  = 10_000_000
WIN  = 1_000_000

# ─────────────────────────────────────────────
#  ZOBRIST HASHING  (untuk Transposition Table)
# ─────────────────────────────────────────────
random.seed(42)
ZOBRIST_TABLE = [
    [[random.getrandbits(64) for _ in range(3)]
     for _ in range(BOARD_SIZE)]
    for _ in range(BOARD_SIZE)
]

# ─────────────────────────────────────────────
#  PAPAN
# ─────────────────────────────────────────────
class Board:
    def __init__(self):
        self.grid     = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self.hash_key = 0
        self.moves    = []   # riwayat langkah [(r,c,player)]

    def copy(self):
        b = Board()
        b.grid     = [row[:] for row in self.grid]
        b.hash_key = self.hash_key
        b.moves    = self.moves[:]
        return b

    def place(self, r, c, player):
        self.grid[r][c]  = player
        self.hash_key   ^= ZOBRIST_TABLE[r][c][player]
        self.moves.append((r, c, player))

    def undo(self, r, c, player):
        self.hash_key   ^= ZOBRIST_TABLE[r][c][player]
        self.grid[r][c]  = EMPTY
        if self.moves and self.moves[-1] == (r, c, player):
            self.moves.pop()

    def is_valid(self, r, c):
        return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE

    def is_empty(self, r, c):
        return self.grid[r][c] == EMPTY

    # ── Kandidat langkah (radius 1, top-K) ──
    def get_candidates(self):
        occupied = set()
        neighbors = set()
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if self.grid[r][c] != EMPTY:
                    occupied.add((r, c))
                    for dr in range(-CANDIDATE_RADIUS, CANDIDATE_RADIUS + 1):
                        for dc in range(-CANDIDATE_RADIUS, CANDIDATE_RADIUS + 1):
                            nr, nc = r + dr, c + dc
                            if self.is_valid(nr, nc) and self.is_empty(nr, nc):
                                neighbors.add((nr, nc))

        # Jika papan kosong → tengah
        if not neighbors:
            return [(BOARD_SIZE // 2, BOARD_SIZE // 2)]

        # Move ordering: skor cepat lalu pilih top-K
        scored = [(quick_score(self, r, c), r, c) for r, c in neighbors]
        scored.sort(key=lambda x: -x[0])
        return [(r, c) for _, r, c in scored[:TOP_K_CANDIDATES]]

    # ── Cek apakah ada pemenang ──
    def check_win(self, r, c, player):
        dirs = [(0,1),(1,0),(1,1),(1,-1)]
        for dr, dc in dirs:
            cnt = 1
            for s in (1, -1):
                nr, nc = r + s*dr, c + s*dc
                while self.is_valid(nr, nc) and self.grid[nr][nc] == player:
                    cnt += 1
                    nr += s*dr
                    nc += s*dc
            if cnt >= WIN_LENGTH:
                return True
        return False

    def is_full(self):
        return all(self.grid[r][c] != EMPTY
                   for r in range(BOARD_SIZE) for c in range(BOARD_SIZE))

    def display(self):
        # Header kolom: setiap sel lebar 3 karakter
        cols = "    " + "".join(f"{c:3}" for c in range(BOARD_SIZE))
        print(cols)
        for r in range(BOARD_SIZE):
            row = f"{r:2} "
            for c in range(BOARD_SIZE):
                v = self.grid[r][c]
                row += ("  X" if v == BLACK else "  O" if v == WHITE else "  .")
            print(row)
        print()


# ─────────────────────────────────────────────
#  FUNGSI EVALUASI
# ─────────────────────────────────────────────
PATTERN_SCORES = {
    # (count, open_ends) : skor
    (5, 0): WIN, (5, 1): WIN, (5, 2): WIN,
    (4, 2): 50_000,   # open-four  → hampir menang
    (4, 1): 10_000,   # half-open four
    (4, 0): 0,
    (3, 2): 5_000,    # open-three
    (3, 1): 500,
    (3, 0): 0,
    (2, 2): 200,
    (2, 1): 50,
    (2, 0): 0,
    (1, 2): 10,
    (1, 1): 5,
    (1, 0): 0,
}

def count_pattern(board, r, c, dr, dc, player):
    """Hitung panjang rentetan dan jumlah ujung terbuka."""
    cnt    = 1
    open_e = 0
    # arah maju
    nr, nc = r + dr, c + dc
    while board.is_valid(nr, nc) and board.grid[nr][nc] == player:
        cnt += 1; nr += dr; nc += dc
    if board.is_valid(nr, nc) and board.grid[nr][nc] == EMPTY:
        open_e += 1
    # arah mundur
    nr, nc = r - dr, c - dc
    while board.is_valid(nr, nc) and board.grid[nr][nc] == player:
        cnt += 1; nr -= dr; nc -= dc
    if board.is_valid(nr, nc) and board.grid[nr][nc] == EMPTY:
        open_e += 1
    return cnt, open_e

def score_position(board, player):
    """Skor heuristik total untuk `player`."""
    opp   = WHITE if player == BLACK else BLACK
    total = 0
    dirs  = [(0,1),(1,0),(1,1),(1,-1)]
    counted = set()

    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board.grid[r][c] != EMPTY:
                p = board.grid[r][c]
                sign = 1 if p == player else -1
                for dr, dc in dirs:
                    key = (r, c, dr, dc, p)
                    if key in counted:
                        continue
                    # Tandai semua sel dalam rentetan ini
                    nr, nc = r, c
                    while board.is_valid(nr, nc) and board.grid[nr][nc] == p:
                        counted.add((nr, nc, dr, dc, p))
                        nr += dr; nc += dc
                    cnt, open_e = count_pattern(board, r, c, dr, dc, p)
                    if cnt >= 5:
                        total += sign * WIN
                    else:
                        total += sign * PATTERN_SCORES.get((cnt, open_e), 0)
    return total

def quick_score(board, r, c):
    """Skor cepat sebuah sel untuk move ordering."""
    s = 0
    for player in (BLACK, WHITE):
        board.grid[r][c] = player
        for dr, dc in [(0,1),(1,0),(1,1),(1,-1)]:
            cnt, open_e = count_pattern(board, r, c, dr, dc, player)
            s += PATTERN_SCORES.get((min(cnt,5), open_e), 0)
        board.grid[r][c] = EMPTY
    return s


# ─────────────────────────────────────────────
#  STATISTIK PENCARIAN
# ─────────────────────────────────────────────
class Stats:
    def __init__(self):
        self.leaf_nodes = 0
        self.tt_hits    = 0
        self.reset()

    def reset(self):
        self.leaf_nodes = 0
        self.tt_hits    = 0


# ─────────────────────────────────────────────
#  ALGORITMA 1 — ALPHA-BETA PRUNING + TRANSPOSITION TABLE
# ─────────────────────────────────────────────
TT_EXACT = 0; TT_LOWER = 1; TT_UPPER = 2

def alphabeta_tt(board, depth, alpha, beta, player, last_move, stats, tt):
    """Alpha-Beta Pruning dengan Transposition Table."""
    orig_alpha = alpha

    # --- Cek TT ---
    tt_entry = tt.get(board.hash_key)
    if tt_entry and tt_entry['depth'] >= depth:
        flag, val = tt_entry['flag'], tt_entry['value']
        if flag == TT_EXACT:
            stats.tt_hits += 1
            return val, None
        elif flag == TT_LOWER:
            alpha = max(alpha, val)
        elif flag == TT_UPPER:
            beta  = min(beta,  val)
        if alpha >= beta:
            stats.tt_hits += 1
            return val, None

    # --- Terminal / cek menang ---
    if last_move:
        lr, lc, lp = last_move
        if board.check_win(lr, lc, lp):
            stats.leaf_nodes += 1
            # Pemain yang baru saja bergerak menang → buruk bagi `player` saat ini
            return -WIN - depth, None

    candidates = board.get_candidates()
    if depth == 0 or not candidates:
        stats.leaf_nodes += 1
        return score_position(board, player), None

    opp      = WHITE if player == BLACK else BLACK
    best_val = -INF
    best_mv  = None

    for r, c in candidates:
        board.place(r, c, player)
        val, _ = alphabeta_tt(board, depth-1, -beta, -alpha, opp, (r,c,player), stats, tt)
        val = -val
        board.undo(r, c, player)

        if val > best_val:
            best_val = val
            best_mv  = (r, c)
        alpha = max(alpha, val)
        if alpha >= beta:
            break

    # --- Simpan ke TT ---
    flag = (TT_EXACT if orig_alpha < best_val < beta
            else TT_UPPER if best_val <= orig_alpha
            else TT_LOWER)
    tt[board.hash_key] = {'depth': depth, 'flag': flag, 'value': best_val}
    return best_val, best_mv


def get_move_alphabeta(board, player, depth):
    stats = Stats()
    tt    = {}
    t0    = time.perf_counter()
    _, mv = alphabeta_tt(board, depth, -INF, INF, player, None, stats, tt)
    elapsed = time.perf_counter() - t0
    return mv, stats, elapsed


# ─────────────────────────────────────────────
#  ALGORITMA 2 — NEGASCOUT (Principal Variation Search)
# ─────────────────────────────────────────────
def negascout(board, depth, alpha, beta, player, last_move, stats):
    """NegaScout / Principal Variation Search."""
    # --- Terminal / cek menang ---
    if last_move:
        lr, lc, lp = last_move
        if board.check_win(lr, lc, lp):
            stats.leaf_nodes += 1
            return -WIN - depth, None

    candidates = board.get_candidates()
    if depth == 0 or not candidates:
        stats.leaf_nodes += 1
        return score_position(board, player), None

    opp      = WHITE if player == BLACK else BLACK
    best_val = -INF
    best_mv  = None

    for i, (r, c) in enumerate(candidates):
        board.place(r, c, player)

        if i == 0:
            # Jendela penuh untuk langkah pertama (PV node)
            val, _ = negascout(board, depth-1, -beta, -alpha, opp, (r,c,player), stats)
            val = -val
        else:
            # Jendela nol (null window search)
            val, _ = negascout(board, depth-1, -alpha-1, -alpha, opp, (r,c,player), stats)
            val = -val
            # Re-search jika ternyata lebih baik
            if alpha < val < beta:
                val, _ = negascout(board, depth-1, -beta, -val, opp, (r,c,player), stats)
                val = -val

        board.undo(r, c, player)

        if val > best_val:
            best_val = val
            best_mv  = (r, c)
        alpha = max(alpha, val)
        if alpha >= beta:
            break

    return best_val, best_mv


def get_move_negascout(board, player, depth):
    stats = Stats()
    t0    = time.perf_counter()
    _, mv = negascout(board, depth, -INF, INF, player, None, stats)
    elapsed = time.perf_counter() - t0
    return mv, stats, elapsed


# ─────────────────────────────────────────────
#  HELPER TAMPILAN
# ─────────────────────────────────────────────
def symbol(player):
    return "X" if player == BLACK else "O"

def player_name(player, algo=None):
    sym = symbol(player)
    if algo:
        return f"Komputer-{sym} ({algo})"
    return f"Manusia-{sym}"

def print_header():
    print("=" * 60)
    print("        GOMOKU 15x15  —  UAS DAA TI4AR")
    print("  Algoritma: NegaScout (PVS)  vs  Alpha-Beta + TT")
    print("=" * 60)

def print_stats(name, stats, elapsed):
    print(f"  [{name}] Leaf nodes: {stats.leaf_nodes:,}  |  "
          f"TT hits: {stats.tt_hits:,}  |  Waktu: {elapsed:.4f}s")


# ─────────────────────────────────────────────
#  PEMILIHAN MODE
# ─────────────────────────────────────────────
def choose_mode():
    print("\nPilih Mode Permainan:")
    print("  1. Manusia vs Manusia")
    print("  2. Manusia vs Komputer")
    print("  3. Komputer vs Komputer  (pengujian algoritma)")
    while True:
        try:
            m = int(input("Pilihan (1/2/3): ").strip())
            if m in (1, 2, 3):
                return m
        except ValueError:
            pass
        print("  Input tidak valid, coba lagi.")

def choose_algo(label="Komputer"):
    print(f"\nPilih algoritma untuk {label}:")
    print("  1. NegaScout / PVS")
    print("  2. Alpha-Beta Pruning + Transposition Table")
    while True:
        try:
            a = int(input("Pilihan (1/2): ").strip())
            if a in (1, 2):
                return ("NegaScout", get_move_negascout) if a == 1 \
                       else ("AB+TT", get_move_alphabeta)
        except ValueError:
            pass
        print("  Input tidak valid, coba lagi.")

def choose_depth(label=""):
    print(f"\nPilih kedalaman pencarian{' '+label if label else ''} (1-4, disarankan 2-3):")
    while True:
        try:
            d = int(input("Kedalaman: ").strip())
            if 1 <= d <= 4:
                return d
        except ValueError:
            pass
        print("  Masukkan angka 1-4.")

def get_human_move(board, player):
    while True:
        try:
            raw = input(f"  Giliran {symbol(player)} → masukkan baris kolom (0-14): ").strip()
            parts = raw.split()
            if len(parts) != 2:
                raise ValueError
            r, c = int(parts[0]), int(parts[1])
            if not board.is_valid(r, c):
                print("  Posisi di luar papan.")
                continue
            if not board.is_empty(r, c):
                print("  Posisi sudah terisi.")
                continue
            return r, c
        except ValueError:
            print("  Format salah. Contoh: 7 7")


# ─────────────────────────────────────────────
#  KOMPUTER VS KOMPUTER — PENGUJIAN LENGKAP
# ─────────────────────────────────────────────
def run_cvsc_test():
    """Jalankan pengujian otomatis dengan berbagai depth dan giliran."""
    print("\n" + "=" * 60)
    print("  MODE PENGUJIAN: Komputer vs Komputer")
    print("  Algoritma X: NegaScout/PVS")
    print("  Algoritma O: Alpha-Beta Pruning + TT")
    print("=" * 60)

    depths = [2, 3, 4]
    # Setiap depth diuji 2x: X duluan dan O duluan
    summary = []

    for depth in depths:
        for first_player in (BLACK, WHITE):
            label = f"Depth={depth}, Giliran1={'X(NegaScout)' if first_player==BLACK else 'O(AB+TT)'}"
            print(f"\n{'─'*60}")
            print(f"  Skenario: {label}")
            print(f"{'─'*60}")

            board = Board()
            current = first_player
            result  = None

            total_stats = {BLACK: Stats(), WHITE: Stats()}
            total_time  = {BLACK: 0.0,    WHITE: 0.0}
            move_count  = 0

            while True:
                algo_name = "NegaScout" if current == BLACK else "AB+TT"
                get_move  = get_move_negascout if current == BLACK else get_move_alphabeta

                mv, stats, elapsed = get_move(board, current, depth)
                total_stats[current].leaf_nodes += stats.leaf_nodes
                total_stats[current].tt_hits    += stats.tt_hits
                total_time[current]             += elapsed
                move_count += 1

                if mv is None:
                    result = "SERI"
                    break

                r, c = mv
                board.place(r, c, current)
                board.display()
                print(f"  Giliran {move_count}: {algo_name}({symbol(current)}) → ({r},{c})  "
                      f"[LN={stats.leaf_nodes:,} | t={elapsed:.4f}s]")

                if board.check_win(r, c, current):
                    result = f"{algo_name} ({symbol(current)}) MENANG"
                    break
                if board.is_full():
                    result = "SERI"
                    break

                current = WHITE if current == BLACK else BLACK

            print(f"\n  >>> Hasil: {result}")
            print(f"  NegaScout (X) — Total LN: {total_stats[BLACK].leaf_nodes:,}  "
                  f"| Total Waktu: {total_time[BLACK]:.4f}s")
            print(f"  AB+TT     (O) — Total LN: {total_stats[WHITE].leaf_nodes:,}  "
                  f"| TT Hits: {total_stats[WHITE].tt_hits:,}  "
                  f"| Total Waktu: {total_time[WHITE]:.4f}s")

            summary.append({
                'depth'   : depth,
                'first'   : 'X' if first_player == BLACK else 'O',
                'ln_neg'  : total_stats[BLACK].leaf_nodes,
                'ln_ab'   : total_stats[WHITE].leaf_nodes,
                'tt_hits' : total_stats[WHITE].tt_hits,
                't_neg'   : total_time[BLACK],
                't_ab'    : total_time[WHITE],
                'result'  : result,
            })

    # ── Ringkasan Tabel ──
    print("\n" + "=" * 60)
    print("  RINGKASAN HASIL PENGUJIAN")
    print("=" * 60)
    hdr = f"{'Depth':>6} {'Giliran1':>10} | {'LN NegaScout':>14} {'LN AB+TT':>10} "  \
          f"{'TT Hits':>9} | {'T NegaScout':>13} {'T AB+TT':>10} | {'Hasil':>25}"
    print(hdr)
    print("-" * len(hdr))
    for s in summary:
        print(f"{s['depth']:>6} {s['first']:>10} | "
              f"{s['ln_neg']:>14,} {s['ln_ab']:>10,} "
              f"{s['tt_hits']:>9,} | "
              f"{s['t_neg']:>12.4f}s {s['t_ab']:>9.4f}s | "
              f"{s['result']:>25}")
    print("=" * 60)


# ─────────────────────────────────────────────
#  GAME LOOP UTAMA
# ─────────────────────────────────────────────
def play_game():
    print_header()
    mode = choose_mode()
    board = Board()

    # Konfigurasi pemain
    if mode == 1:
        config = {
            BLACK: ('Manusia', None, None),
            WHITE: ('Manusia', None, None),
        }
        depth_b = depth_w = None

    elif mode == 2:
        human_side = None
        while human_side not in ('1', '2'):
            human_side = input("\nAnda bermain sebagai: 1=X (duluan) / 2=O: ").strip()
        human_player = BLACK if human_side == '1' else WHITE
        comp_player  = WHITE if human_player == BLACK else BLACK

        algo_name, get_mv = choose_algo("Komputer")
        depth_c = choose_depth("Komputer")

        if human_player == BLACK:
            config = {
                BLACK: ('Manusia', None, None),
                WHITE: (algo_name, get_mv, depth_c),
            }
        else:
            config = {
                BLACK: (algo_name, get_mv, depth_c),
                WHITE: ('Manusia', None, None),
            }
        depth_b = depth_w = depth_c

    else:  # mode 3
        # Tawari pengujian otomatis lengkap
        print("\nOpsi:")
        print("  1. Satu pertandingan (pilih algo & depth manual)")
        print("  2. Pengujian lengkap semua skenario (depth 2-4)")
        opt = input("Pilihan (1/2): ").strip()
        if opt == '2':
            run_cvsc_test()
            return

        algo_b, get_mv_b = choose_algo("Komputer X (giliran 1)")
        depth_b          = choose_depth("Komputer X")
        algo_w, get_mv_w = choose_algo("Komputer O (giliran 2)")
        depth_w          = choose_depth("Komputer O")
        config = {
            BLACK: (algo_b, get_mv_b, depth_b),
            WHITE: (algo_w, get_mv_w, depth_w),
        }

    # ── Loop permainan ──
    current    = BLACK
    move_count = 0

    while True:
        board.display()
        name, get_mv, depth = config[current]
        sym = symbol(current)

        print(f"Giliran {move_count + 1} — {name} ({sym})")

        if get_mv is None:
            r, c = get_human_move(board, current)
            board.place(r, c, current)
        else:
            print("  Komputer sedang berpikir…")
            mv, stats, elapsed = get_mv(board, current, depth)
            if mv is None:
                print("Tidak ada langkah tersisa. SERI!")
                break
            r, c = mv
            board.place(r, c, current)
            print(f"  Komputer memilih: ({r}, {c})")
            print_stats(name, stats, elapsed)

        move_count += 1

        if board.check_win(r, c, current):
            board.display()
            print(f"\n{'='*60}")
            print(f"  🎉  {name} ({sym}) MENANG pada giliran {move_count}!")
            print(f"{'='*60}\n")
            break

        if board.is_full():
            board.display()
            print("\n  Papan penuh — SERI!")
            break

        current = WHITE if current == BLACK else BLACK

    input("Tekan Enter untuk keluar…")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    while True:
        play_game()
        again = input("Main lagi? (y/n): ").strip().lower()
        if again != 'y':
            print("Terima kasih telah bermain Gomoku!")
            break