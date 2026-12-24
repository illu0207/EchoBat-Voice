"""Traditional Chinese presentation strings. Keep identifiers, control keys and DSP data intact."""
import re
from functools import lru_cache

_LABELS = """
Observatory|天文台
Clap|拍手
Tongue click|彈舌
Whistle|口哨
Hum|哼聲
Easy|簡單
Normal|普通
Hard|困難
High|高
Low|低
Medium|中
Extreme|極高
Silent|無噪聲
On|開
Off|關
OFF|關
ON|開
Auto|自動
Automatic|自動收音
Hold V|按住 V
5 seconds|5 秒
Cave noise|洞穴噪聲
cave noise|洞穴噪聲
Directional|定向掃描
Difficulty|難度
Microphone off|麥克風已關閉
INPUT SETUP|輸入設定
Default input device|系統預設輸入裝置
Device index • Auto uses default|裝置編號 • 自動使用系統預設
Enable & calibrate|啟用並校正
Stop microphone|停止收音
Easy is clearest for a first live run.|第一次使用麥克風建議選簡單。
Offline WAV test|離線試玩
Blind map practice|盲飛預覽地圖
Windows microphone access must be enabled for desktop apps. Offline WAV test runs without input hardware.|請在 Windows 允許桌面應用程式使用麥克風。也可以直接選離線試玩。
Headphones|耳機
Speakers|喇叭
Sensitivity gate|觸發門檻
Listen|收音方式
Footstep audio|腳步音效
Offline recording|離線錄音
Morphology|形態學處理
Kernel|核心大小
Echo playback|回波播放
Time expansion|時間拉伸倍率
Closing|閉運算
Dilation|膨脹
Erosion|侵蝕
Opening|開運算
Recorded WAV input|離線錄音
Live microphone|即時麥克風
Live input · 100 ms|即時輸入 · 100 ms
Last captured sound|上次收音
Captured RMS|輸入 RMS
CLIPPED|削波
Calibrating noise floor…|正在校正底噪…
Peak|峰值
Gate|門檻
Floor|底噪
Playback gate active|播放時暫停收音
Press Space to transmit the selected WAV|按空白鍵發送錄音
Make a sound to scan|發聲掃描
Hold V and make a sound|按住 V 發聲
O   /   Voice needs live mode|O   /   語音指令需啟用麥克風
Hold O  /  Say a direction|按住 O 說出方向
G  Camera off   /   Gesture attack|G  開啟攝影機   /   手勢攻擊
G  Camera on   /   F3  Method|G  關閉攝影機   /   F3  辨識方式
Fist, then open your palm within 1 s|握拳後一秒內張開手掌
Starting camera...|攝影機啟動中…
21 landmarks|21 個關節點
Gesture model|手勢模型
Skin mask|膚色遮罩
Recharging|冷卻中
G off   /   F3 method   /|G 關閉   /   F3 辨識方式   /
OFFLINE WAV TEST|離線錄音
LIVE MICROPHONE|即時麥克風
MAP DEMO|全圖展示
DEMO|技術展示
ASSISTED|輔助模式
QUEST|水晶任務
FREE FLIGHT|自由探索
Matched filter|匹配濾波
HEALTH|生命
ENERGY|能量
TIME|時間
EMISSIONS|發射
ACCEPTED|有效掃描
IMPACTS|碰撞
Patrol|巡邏
Chase|追逐
Stunned|暈眩
beams accepted|方向收到有效回波
No reliable return|沒有可靠回波
Route assist on|已開啟路線引導
Route hidden|已關閉路線引導
Press G to enable camera first|請先按 G 啟用攝影機
Skin sample updated|已更新膚色樣本
Waiting for camera|等待攝影機
Next scan: Wiener + OMP|下一發使用 Wiener + OMP
Next scan: whitened filter|下一發使用白化濾波
Finish one scan to compare images|請先完成一次掃描再比較影像
Finish the voice command first|請先完成語音指令
Selected|已選取
Space to transmit|按空白鍵發送
Creature contact|碰到洞穴生物
Shockwave|震擊
No target in reach|範圍內沒有目標
stunned|隻生物暈眩
Shield broken  /  Collect the last crystal|護盾已破壞，收集最後一顆水晶
Reveal the hidden gate|尋找隱藏之門
Read the echo glyph|解讀回聲符紋
Break the guardian shield|打破守衛護盾
Reach the exit|前往出口
All three crystals restored. Fly to the exit.|水晶已集齊，飛向出口。
Seal broken. Fly onto the crystal to collect it.|封印已解開，飛到水晶上收集。
Follow the beacon. Get within 1.3 m with a clear view.|靠近金色標記至 1.3 m 內，避開障礙。
Aim here or use Q for 360. Clap or click for fine detail.|瞄準或按 Q 環掃，試試短促清晰的聲音。
Move half a cell or turn 36 degrees. Scan the glyph again.|移動半格或轉向 36° 再次掃描。
Scan the glyph twice from different positions or angles.|從不同位置或角度掃描兩次。
Locked! Fist then palm, or J for an assisted shockwave.|已鎖定！握拳再張開，或按 J 震擊。
Scan the guardian first. Use Q for a full sweep.|按 Q 切換環掃，先鎖定守衛。
H   Route assist|H   路線引導
H   Route on  /  Assisted|H   已開啟路線引導
Next|待發
Last|上次
1 Clap   2 Click   3 Whistle   4 Hum     /     Space sends|1 拍手   2 彈舌   3 口哨   4 哼聲     /     空白鍵發送
Calibrating...|校正中…
Send your first pulse|發出第一道聲波
Bandwidth shapes the pulse.|頻寬影響波帶寬度。
Gold dots mark detected returns.|金色光點代表有效回波。
Processing pulse...|處理聲波中…
Playback muted|暫停播放
Range|射程
Echo|回波
Heard|聽距
BW|頻寬
cm detail|cm 解析度
IMAGE STAGES|影像處理
FILTER ON|濾波開
FILTER OFF|濾波關
GOLD   /   INFERRED|金色為推測
Points|散點
Denoise|降噪
Contour|輪廓
Bridge|補線
O    /    VOICE|O    /    語音方向
G   /   FIST + PALM|G   /   握拳後張掌
F3 method   C calibrate|F3 辨識方式   C 校正
J   Assisted shockwave|J   鍵盤輔助震擊
Ready   /   1.5 m|就緒   /   1.5 m
LOCK|鎖定
Recharge|冷卻
Open now|現在張掌
FIELD ALBUM    /    HOLD P|探索相簿    /    按住 P
Recovered color|已復原色彩
of 3 crystals|／ 3 顆水晶
WASD  Fly    ·    Q  Sweep    ·    F  Image    ·    E  Filter    ·    Tab  Signal    ·    P  Photo    ·    M  Map    ·    H  Route    ·    F1  Demo    ·    Esc  Pause|WASD 飛行  ·  Q 掃描  ·  B 慢動作  ·  F 影像  ·  E 濾波  ·  Tab 訊號  ·  P 照片  ·  M 全圖  ·  H 引導  ·  F1 展示  ·  Esc 暫停
1–4  WAV   ·   Space  Send|1–4 錄音   ·   空白鍵發送
VOICE    /    MFCC    ·    13 coefficients|語音    /    MFCC    ·    13 維係數
LISTENING|收音中
Time runs left to right|時間從左往右
Class scores below|下方顯示分類分數
Hold a fist, then open|握拳後張開手掌
G    Close camera|G    關閉攝影機
Recognizing...|辨識中…
Live microphone required|請啟用麥克風
Hold O longer|請按住 O 久一點
Camera lost / G retries|攝影機中斷，按 G 重試
Wait for calibration|等待校正完成
Listening... release O|收音中，放開 O 送出
Manual override|手動控制
ARMED|已就緒
FIST|握拳
Rejected|未採用
Camera failed|攝影機啟動失敗
Check camera access. G retries. F3 switches method.|請檢查權限，G 重試，F3 切換方法。
Ground truth walls|真實牆面
Exit marker|出口標記
Monsters and patrols|生物與巡邏路線
Hearing radii|聽覺範圍
Ray paths and scan cone|聲束與掃描角度
True reflections|真實反射點
Estimated reflections|估計反射點
Estimated map|估計地圖
Shortest path|最短路線
Freeze monsters|凍結生物
Freeze player|固定玩家
Infinite health|無限生命
Infinite energy|無限能量
Disable timer|停止計時
Demo overlay|展示設定
Settings apply to this flight. F1 returns to Normal mode.|設定僅套用至本局，按 F1 返回一般模式。
Demo noise|展示噪聲
SCAN REVIEW    /    FLIGHT PAUSED|影像對照    /    遊戲已暫停
Scan|掃描
Audio filter|聲音濾波
accepted beams|有效聲束
01    /    Before    ·    Echo points|01    /    處理前    ·    回波散點
02    /    After    ·    Image processing|02    /    處理後    ·    影像重建
wall pixels|牆面像素
Retained|保留
Added|新增
Removed|移除
Median filter|中值濾波
Gaussian filter|高斯濾波
Red marks former wall pixels for comparison only. Added pixels are estimates.|紅色表示被移除的牆面像素，僅供對照。新增像素為推估結果。
Detail|解析度
Audible|聽距
Previous pulse|上一發
Esc   Resume flight     ·     The same recording, audio filter, scale and crop are used on both sides.|Esc 繼續飛行     ·     左右兩圖使用同一段錄音、相同聲音濾波、比例與裁切範圍。
FLIGHT REPORT    /    SIMULATED WALL ECHOES|飛行結算    /    模擬牆面回波
FLIGHT REPORT|飛行結算
Exit reached|成功抵達出口
Game over|探索結束
Assisted|已用輔助
Score|分數
scans|次掃描
wall rays|道牆面聲束
empty rays|道無牆聲束
paired returns|組配對回波
evaluation pixels|個評估像素
Metric|指標
Baseline|基準
Audio DSP|聲音處理
Audio + image|聲音與影像處理
Unwhitened detector|未經白化的偵測器
Filtered detector|濾波後偵測
Filtered detector and cleaned map|濾波後偵測與地圖降噪
No scans recorded|尚無掃描紀錄
RMSE on paired returns|配對回波 RMSE
RMSE on all returned wall rays|全部有效牆面回波 RMSE
Missed wall rays|漏報牆面聲束
False echoes on empty rays|無牆聲束誤報
Wall IoU|牆面 IoU
Wall recall|牆面召回率
False wall pixels|誤判牆面像素
Pipeline time per scan|每次掃描處理時間
All maps use the union of observed pixels. Image cleanup changes the map only. Times exclude capture, drawing and playback.|各地圖採用觀測像素聯集。影像降噪只影響地圖。處理時間不含收音、繪圖和播放。
Photo & stats|照片與統計
New maze|新迷宮
Paired RMSE uses wall rays detected by both methods. A dash means there were no applicable measurements.|配對 RMSE 僅計算兩種方法皆偵測到的牆面聲束。橫線表示無適用量測。
Fused estimate|融合地圖
From detected echoes|由偵測回波建立
Photograph restored|照片復原
Reference maze|參考迷宮
Time|時間
Sound emissions|聲波發射次數
Successful / failed scans|成功／失敗掃描
Valid beams|有效聲束
Wall collisions|碰撞牆面
Creature contacts|碰撞生物
Health / Energy|生命／能量
Observed wall IoU|觀測牆面 IoU
Exploration coverage|探索覆蓋率
Echo crystals|回聲水晶
DSP comparison|DSP 對照
Accuracy is evaluated within observations. Coverage uses the entire map.|準確度僅評估觀測區域，覆蓋率以完整地圖計算。
REPLAY MODE|歷史掃描
SIGNAL INSPECTOR|訊號檢視
Same stored recording, received samples and noise on both filters.|兩種濾波共用相同錄音、接收樣本和噪聲。
Inspect the captured input and both analyses of the last received waveform.|檢視上一次的輸入波形、接收訊號與兩種分析結果。
Transmit a pulse to populate the echo and range charts.|請先發送一發聲波，再檢視回波與距離。
Raw|原始
Adaptive|自適應
Whitened|白化
Newer|較新
Older|較舊
Latest scan|最新掃描
Captured microphone / WAV|輸入錄音
Autocorrelation|自相關
Input FFT magnitude|輸入 FFT 幅度
Comparison map|對照地圖
Dominant|主頻
Centroid|頻譜重心
90% bandwidth|90% 有效頻寬
Estimated SNR|估計 SNR
Gold dot  Accepted peak  ·  Purple ring  Rejected peak|金點為採用峰  ·  紫圈為未採用峰
Gold line  True delay|金線為模擬延遲
Truth|參考距離
Measured SNR|量測 SNR
Received echo|接收回波
Whitened output|白化輸出
Band-pass output|帶通濾波輸出
FFT magnitude · relative dB|FFT 幅度 · 相對 dB
Transmitted recording|發射錄音
Transmitted chirp|發射掃頻
Wiener response|Wiener 響應
Inverse score · positive lag|逆濾波分數 · 正延遲
Cross-correlation · positive lag|互相關 · 正延遲
IMAGE TO MAZE|照片建立迷宮
Next sample|下一張
Rebuild|重新建立
Compare photo edges and the wall grid on the same image.|在原圖上比較照片邊緣與迷宮牆面。
Corners on connected edges increase the cost of carving through those walls.|連續邊緣上的角點能提高牆面保留權重。
Original|原始
Input image|輸入照片
Maze|迷宮
Influence|影響範圍
Hough lines|霍夫直線
contour segments|輪廓線段
structure pixels|結構像素
Corners|角點
Edges|邊緣
Maze size|迷宮尺寸
Hide maze|隱藏迷宮
Preview hidden|已隱藏預覽
retained corners|個保留角點
edge pixels|個邊緣像素
steps to exit|步到出口
dead ends|個死巷
Cyan = maze wall     Gold = Canny photo edge|青色為迷宮牆面，金色為 Canny 影像邊緣
Cyan start · Gold exit|青色起點 · 金色出口
Wall protection weights|牆面保留權重
DSP LABORATORY|DSP   /   實驗模式
candidates|個候選峰
candidate|個候選峰
Assist|輔助
Gate needs two clear returns and resolution below 13 cm|需要兩道清晰回波，距離解析度須在 13 cm 以內
Blind flight|聽音盲飛
WASD moves and turns. Follow the repeating exit bell.|用 WASD 移動和轉向，跟著重複響起的出口鈴聲前進。
Last transmitted sound|上次發射聲
Make a short sound to hear the echo.|發出短促聲音來聽回波。
Photo → Harris corners and edges → maze|照片 → Harris 角點與邊緣 → 迷宮
Echo → delay → distance|回波 → 延遲 → 距離
No usable return|沒有可用回波
Transmit a pulse to see its measured return.|發聲後即可查看回波與測距結果。
Scanning…|掃描中…
confidence|可信度
Filter|濾波
Image|影像
Inverse|逆濾波
Sonar controls|聲納控制
Tab restores the DSP panel.|按 Tab 回到訊號面板。
Farthest return|最遠回波
Health|生命
Energy|能量
Resolution|解析度
resolution|解析度
audible|聽距
beams|道聲束
Normal flight|一般飛行
Crystal quest|水晶任務
Offline WAV|離線錄音
Microphone|麥克風
Glyph|符紋
Stuns|暈眩
Crystals|水晶
Unsolved|未解鎖
RING|圓環
TRIANGLE|三角形
DIAMOND|菱形
Stable counts repeat fits within 1 cm.|穩定次數為 1 cm 內重複擬合的次數。
Silent mode skips the repeat test.|無噪聲模式跳過重複測試。
Removal and rival tests measure how|移除與競爭峰測試用來衡量
much a fit improves reconstruction.|擬合對重建效果的貢獻。
No target|無目標
confirmed|已確認
Color|彩色
Gray|灰階
Grayscale|灰階
Binary|二值化
Ratio below|比值低於
Noise|噪聲
Wall|牆面
Angle|角度
Open|開放
Coverage|覆蓋率
Captured|已收音
Space  Transmit WAV|空白鍵 發送錄音
Scan mode|掃描模式
Whiten|白化
Pause|暫停
Echo crystal · +12 energy|回聲水晶 · 能量 +12

Recording|錄音
Source gain|輸入增益
Target distance (m)|目標距離 (m)
Receiver noise|接收噪聲
Live capture|現場收音
Captured waveform|錄音波形
FFT magnitude|FFT 幅度
Bandwidth|頻寬
Estimated|估計
Error|誤差
Confidence|可信度
Four noise levels, same scan position|固定掃描位置，四種噪聲強度
Shared distance and reused noise sequence. Each waveform retains its amplitude.|使用相同距離與相同噪聲序列，每段波形保留自身振幅。
Both filters analyze exactly the same captured buffer. Gold marks true delay.|兩種濾波器分析同一段接收訊號，金色標記模擬延遲。
Same recording, spawn position and angular samples. Receiver noise RMS changes.|固定錄音、位置和角度，改變接收噪聲的 RMS。
Calibrating · stay quiet for one second.|校正中，請安靜一秒。
Whitened correlation|白化互相關
Raw correlation|原始互相關
Echo spectrum|回波頻譜
Estimator|估計方法
Virtual echoes|模擬回波數
Spacing (cm)|間距 (cm)
No usable pulse. Try a short clap or tongue click.|沒有有效脈衝，請試試拍手或彈舌。
Whitened echo|白化回波
Direct-cancelled echo|去除直達聲後的回波
Distance (m)|距離 (m)
Angle (degrees)|角度 (度)
Occlusion|遮擋
Stereo pan|左右聲像
Low-pass|低通
Left channel|左聲道
Right channel|右聲道
Play spatial output|播放空間音效
Play with headphones or ordinary stereo output. Wall occlusion adds attenuation and optional low-pass.|可使用耳機或立體聲喇叭。牆面遮擋會衰減聲音，可另啟用低通濾波。
Input waveform|輸入波形
Virtual receiver   /   mixed signal|虛擬接收器   /   混合訊號
Wiener response   /   threshold|Wiener 響應   /   門檻
Candidate peaks    /    distance in cm|候選峰    /    距離 (cm)
Correlation|互相關
Simulated|模擬值
Used|採用
Review only|僅供檢視
None|無
Direct path only|只有直達聲
No significant fit|無顯著擬合
Input onset|輸入起點
Distance|距離
Removal|移除
Rival test|競爭峰
Stable|穩定
Decision|判定
No fitted returns above the signal and noise thresholds.|未偵測到超過訊號與噪聲門檻的回波。
Truth (cm)|模擬值 (cm)
Sidelobe|旁瓣
Cutoff|門檻
Confidence cutoff|可信度門檻
Fitted peaks|擬合峰
Ratio|比值
Joint fit distances (cm)|Joint fit 距離 (cm)
Original distances (cm)|原始版距離 (cm)
Side peak|旁峰
No candidates|無候選
Gain|增益
Joint fit and Spectral use identical peaks. Select a sound to inspect the noise check or Spectral to switch to Joint fit.|Joint fit 和 Spectral 使用相同峰值。選錄音查看噪聲檢查，點 Spectral 切換至 Joint fit。
Original and Joint fit analyze the same receiver signal. Select a recording for details or Joint fit to change methods.|原始版和 Joint fit 分析同一段接收訊號。選錄音查看細節，點 Joint fit 切換方法。
Original shows the previous estimator. Select a recording to compare its two scoring methods or Original to switch to Spectral.|原始版顯示舊估計器。選錄音比較兩種評分，點原始版切換至 Spectral。
Ratio below 1 sends a Joint fit peak to review. A dash means no extra test. Select Spectral to see Joint fit.|比值小於 1 時只供檢視。橫線代表未額外檢驗。點 Spectral 查看 Joint fit。
Joint fit combines removal, rival and repeat tests. Scores are relative. Select Joint fit to switch to Original.|Joint fit 整合移除、競爭峰和重複測試。分數為相對值，點 Joint fit 切換至原始版。
Original uses fit quality, repeat rate and the lower reconstruction score. The v1 column shows the first scoring method.|原始版使用擬合品質、重複率與較低的重建分數。v1 欄顯示最早的評分。
"""
WORDS=dict(row.split('|',1) for row in _LABELS.splitlines() if row)
WORDS['Height = |gain|']='線高為增益絕對值'
pattern=re.compile(r'(?<![A-Za-z])(?:'+'|'.join(map(re.escape,sorted(WORDS,key=len,reverse=True)))+r')(?![A-Za-z])')

@lru_cache(1500)
def local(message):
    if message in WORDS:return WORDS[message]
    if not re.search('[a-zA-Z]{2}',message) or ':\\' in message:return message
    return pattern.sub(lambda m:WORDS[m.group()],message)

