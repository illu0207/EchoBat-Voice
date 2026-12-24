"""Traditional Chinese for DSP views only. Button identifiers stay in English."""
from contextvars import ContextVar
from .zh_tw import local

active=ContextVar('dsp_labels',default=False)
captions={
    'Advanced':'進階工具', 'Tab   Resume':'Tab   繼續遊戲', 'Esc   Main menu':'Esc   回主選單',
    'Clap':'拍手','Tongue click':'彈舌','Whistle':'口哨','Hum':'哼聲','Last scan':'上次發聲',
    'Sound':'聲音','Echo peaks':'回波峰值','Measured distance':'測得距離','Result':'判定',
    'Single-echo mode':'單回波模式','Separated':'成功分離','Unresolved':'未分離','None':'未偵測到',
    'Photo to maze':'照片如何變成迷宮','Two echoes':'雙回波比較','Advanced tools':'進階分析',
    'M   Map':'M   全圖','Tab   Play':'Tab   返回遊戲','F1   Demo':'F1   展示','Esc   Pause':'Esc   暫停',
    'Acquisition':'這次掃描的結果','Range':'掃描範圍','Bandwidth':'頻寬','Resolution':'距離解析度',
    'Creatures hear':'怪物聽見的範圍','Centroid':'頻譜重心','Returns':'收到回波的方向',
    'Points':'測距點','Denoise':'去雜訊','Edges':'邊緣','Gap fill':'補缺口','Fusion':'融合',
    'Scan to compare five reconstruction stages':'先發聲掃描，就能比較五個地圖重建步驟。',
    'Scan controls':'掃描設定','Q   Directional':'Q   定向掃描','Q   360°':'Q   環形掃描',
    'Y   Multiple':'Y   多重回波','Y   Single':'Y   單一回波','F4   Filter on':'F4   濾波開啟',
    'F4   Filter off':'F4   濾波關閉','T   Auto':'T   自動判斷','T   Wiener':'T   Wiener 濾波',
    'B   Replay':'B   慢動作回放','Inspect':'查看訊號','Compare':'處理前後對照','Photo':'照片分析',
    'Space    Emit selected sound':'按空白鍵發出選取的聲音','X   Scan muted':'掃描已靜音，按 X 恢復',
    'Hold V to scan':'按住 V 發聲掃描','Microphone    /    Automatic':'麥克風自動收音',
    'Source':'原始照片','Harris corners':'Harris 角點','Back to signal lab':'返回 DSP 實驗室',
    'Signal report':'DSP 成效比較','Simulated wall reference':'以模擬牆面為基準','Raw':'原始訊號',
    'Filtered':'濾波後','Filtered + image':'濾波與影像處理後','Detected / expected':'偵測到的回波 / 預期回波',
    'Mean absolute error':'平均絕對誤差（MAE）','Paired RMSE':'共同測得的距離誤差（RMSE）',
    'False echoes':'誤報次數','Wall overlap (IoU)':'牆面重疊率（IoU）','Valid returns':'有效回波比例',
    'Voice ratings':'語音指令正確率','Gesture hits / casts':'手勢命中次數 / 攻擊次數','Not rated':'尚未評分',
    'Play again':'再玩一次','Game results':'遊戲結算','New maze':'新迷宮','Main menu':'主選單',
    'A  Image':'A   影像處理','B  Recordings':'B   聲音比較','C  Filtering':'C   濾波前後',
    'D  Noise':'D   雜訊影響','E  Spatial audio':'E   空間音效','F  Echoes':'F   回波分析',
    'Capture live':'開始收音','Mic off':'關閉麥克風','6 cm demo':'6 cm 示範','Single view':'單筆結果',
    'Compare 4':'比較四種聲音','Enable corners':'啟用角點','Remove corners from maze':'停用角點',
    'Play recorded sample':'播放原始錄音','Back to menu':'回主選單','DSP Lab':'DSP 實驗室',
    'DSP LABORATORY':'訊號與影像處理','Enhanced':'影像增強','Live microphone':'即時麥克風',
    'Recorded Audio Mode':'預錄音檔','Assisted':'已使用輔助',
    'Corner density':'角點密度','Generated maze':'生成的迷宮','Built-in comparison':'範例比較',
    'Tailwind':'順風','Circuit':'電路','Load image':'載入照片','Edges only':'僅使用邊緣',
    'Gradient':'梯度','Smoothed Ixy':'平滑後的 Ixy','Gaussian kernel':'高斯核心大小',
    'NMS window':'NMS 視窗大小','Min spacing':'最小間距','Corner cap':'角點上限',
    'Signed gradient maps show positive values in cyan and negative values in amber.':'梯度圖中，青色代表正值，琥珀色代表負值。',
    'Blank accepted':'無回波時發生誤報','Blank rejected':'無回波時正確排除',
    'Recording':'錄音','Receiver noise':'接收端雜訊',
    'Whitened echo':'白化後的回波','Whitened correlation':'白化後的互相關',
    'Direct-cancelled echo':'去除直達聲後的回波','Open':'無遮擋',
    'Both filters analyze exactly the same captured buffer. Gold marks true delay.':'兩邊使用同一段錄音，金色標記代表模擬的回波延遲。'
}
def display(msg,legacy=False):
    if not active.get():return msg
    if msg in captions:return captions[msg]
    if msg.startswith('F   '):return 'F   '+captions.get(msg[4:],msg[4:])
    if '   /   Assisted' in msg:
        mode=msg.split('   /   ')[0]
        return captions.get(mode,mode)+'   /   已使用輔助'
    if legacy and not any('\u2e80' <= c <= '\u9fff' for c in msg):
        if ' corners ' in msg:
            return msg.replace(' corners',' 個角點').replace(' steps',' 步').replace(' dead ends',' 個死巷').replace(' loops',' 條環路').replace(' ms generation',' ms 生成時間')
        if msg.startswith('Matched '):return msg.replace('Matched','命中').replace('False','誤報')
        if msg.startswith('Left RMS'):return msg.replace('Left','左聲道').replace('Right','右聲道')
        if msg.endswith(' used'):return msg[:-5]+' 已採用'
        return local(msg)
    return msg

