import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mahjong.constants import EAST, SOUTH, WEST, NORTH
from recognizer.myyolo import MYYOLO
from recognizer.mahjong.tile_utils import print_hand_result
from recognizer.mahjong.calcHand import analyze_hand
from recognizer.mahjong.melds import ActionDict, convert_to_melds
from recognizer.mahjong.waits import machi_hai_13
from recognizer.paths import MODELS_DIR, SAMPLES_DIR


def main():
    
    # --- 手牌解析の計算 ---
    
    tile_infos, tile_names = MYYOLO(
        model_path=str(MODELS_DIR / "best.pt"),
        image_path=str(SAMPLES_DIR / "agari3.png"),
    )
    
    for result in tile_infos:
        print(f"Class: {result['class']}, Confidence: {result['conf']:.3f}")
    
    shape = machi_hai_13(tile_names)
    if isinstance(shape, str):
        print('---\n',shape)
    else:
        print(f"---\n待ち：{shape}")
    
    hand, agari, config = analyze_hand(
        tiles=tile_names,
        win='3p',
        has_aka=False,
        melds=[],
        doras=['to','8m'],
        is_riichi=True,
        is_ippatsu=False,
        is_tsumo=True,
        player_wind=WEST,
        round_wind=EAST,
    )

    print_hand_result(hand, agari, config, is_tsumo=True)
    
    # --- 鳴き変換器（toMelds）の確認 ---
    
    tile_names = ['1m','1m','2m','2m','2m','2m','5m','5m','0m','5m','1p','2p','3p','ht','ht','ht']
    
    input_actions: list[ActionDict] = [
        {'target_tiles': [{'tile': '0m', 'fromOther': False}], 'action_type': "kan"},
        {'target_tiles': [{'tile': '2m', 'fromOther': False}, {'tile': '2m', 'fromOther': False}, {'tile': '2m', 'fromOther': False}, {'tile': '2m', 'fromOther': False}], 'action_type': "kan"},
        {'target_tiles': [{'tile': '5m', 'fromOther': True}, {'tile': '5m', 'fromOther': False}, {'tile': '5m', 'fromOther': False}], 'action_type': "pon"},
        {'target_tiles': [{'tile': '1p', 'fromOther': True}, {'tile': '2p', 'fromOther': False}, {'tile': '3p', 'fromOther': False}], 'action_type': "chi"},
        {'target_tiles': [{'tile': 'ht', 'fromOther': True}, {'tile': 'ht', 'fromOther': False}, {'tile': 'ht', 'fromOther': False}], 'action_type': "pon"},
    ]
    
    melds = convert_to_melds(input_actions)
    
    hand_136, win_136, result = analyze_hand(
        tiles=tile_names,
        win='1m',
        melds=melds,
        doras=['1p'],
        has_aka=True,
        is_tsumo=True,
        is_riichi=False,
        is_ippatsu=False,
        player_wind=NORTH,
        round_wind=SOUTH,
    )
    
    print_hand_result(hand_136, win_136, result, is_tsumo=True)

if __name__ == '__main__':
    main()
