using BepInEx;
using BepInEx.Configuration;
using HarmonyLib;
using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.SceneManagement;
using ZeepSDK.Racing;
using ZeepSDK.Level;
using Newtonsoft.Json;
using System.Reflection;
using Zeepkist.Ai.GtrClient;
using Zeepkist.Ai.GtrClient.Models;

namespace Zeepkist.Ai
{
    [BepInPlugin(MyPluginInfo.PLUGIN_GUID, MyPluginInfo.PLUGIN_NAME, MyPluginInfo.PLUGIN_VERSION)]
    [BepInDependency("ZeepSDK")]
    public class Plugin : BaseUnityPlugin
    {
        private Harmony harmony;

        [DllImport("user32.dll", EntryPoint = "SetWindowPos")]
        private static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);

        [DllImport("user32.dll", EntryPoint = "SetWindowText", CharSet = CharSet.Auto)]
        private static extern bool SetWindowText(IntPtr hWnd, string lpString);

        [DllImport("user32.dll", EntryPoint = "GetActiveWindow")]
        private static extern IntPtr GetActiveWindow();

        public static ConfigEntry<bool> EnableAi { get; private set; }
        public static ConfigEntry<bool> ShowGhostPath { get; private set; }
        public static ConfigEntry<float> GameSpeed { get; private set; }
        public static ConfigEntry<int> TelemetryPort { get; private set; }
        public static ConfigEntry<int> InputPort { get; private set; }
        public static ConfigEntry<int> PointsTcpPort { get; private set; }
        public static ConfigEntry<bool> ShowCpHomingLine { get; private set; }
        public static ConfigEntry<float> CpHomingLineWidth { get; private set; }
        public static ConfigEntry<bool> ShowHud { get; private set; }
        public static ConfigEntry<float> HudScale { get; private set; }
        public static ConfigEntry<float> HudPosX { get; private set; }
        public static ConfigEntry<float> HudPosY { get; private set; }
        public static ConfigEntry<bool> ShowRaceTimer { get; private set; }

        private static volatile bool isShuttingDown = false;

        private static UdpClient telemetryClient;
        private static IPEndPoint telemetryEndPoint;
        private static UdpClient inputServer;
        private static IPEndPoint inputEndPoint;
        private static TcpListener pointsTcpListener;

        public static AiInput CurrentInput { get; private set; } = new AiInput();
        public static New_ControlCar playerCar = null;
        private static string currentLevelHash = "Unknown";
        private static GhostVisualizer visualizer = null;
        private static TargetVisualizer targetVisualizer = null;
        private static string lastResetReason = "None";
        private static bool checkpointReached = false;
        private static CheckpointHomingVisualizer homingVisualizer = null;
        private static LidarVisualizer lidarVisualizer = null;
        public static ConfigEntry<bool> ShowLidarRays;
        private static bool isRoundActive = false;
        private static bool isRewardFrozen = false;
        private static float lastFrozenReward = 0f;
        private static float raceStartTime = -1f;
        private static float frozenRaceTime = 0f;
        private static bool isRaceTimerFrozen = false;
        private static float currentAuthorTime = 0f;
        private static int trackTries = 0;
        private static volatile bool pendingReset = false;
        private static volatile bool isPhysicsPaused = false;
        private static volatile float requestedSpeed = 0f;
        private static volatile string pendingTrackLoad = null;
        private static volatile bool isSwitchingTrack = false;
        private static volatile bool pendingGhostFetch = false;
        private static int spawnCount = 0;

        private static GtrClient.GtrClient gtrClient;
        private static List<GhostFrame> cachedFrames = null;
        private static List<List<GhostFrame>> cachedAltGhosts = null;
        private static string cachedHash = "";
        private static List<BlockTriggerFinishOrCheckpoint> currentCheckpoints = new List<BlockTriggerFinishOrCheckpoint>();
        private static BlockTriggerFinishOrCheckpoint currentFinish = null;
        private static int nextCheckpointIndex = 0;
        private static int pendingSpawnIndex = -1;
        private static float[][] latestTargetPositions = null;
        private static readonly object targetLock = new object();
        private static BepInEx.Logging.ManualLogSource staticLogger;

        private static bool ghostLoaded = false;
        private static bool ghostReady = false;
        private static byte[] currentGhostBinary = null;
        private static readonly object ghostLock = new object();
        private static int inputPacketCount = 0;
        private static DateTime lastInputTime = DateTime.MinValue;

        private static string autoTrackName = null;
        private static bool hasAutoLoaded = false;
        private static int winPosX = -1;
        private static int winPosY = -1;
        private static int winWidth = 960;
        private static int winHeight = 540;
        private static int instanceIndex = 1;

        private void Awake()
        {
            staticLogger = Logger;
            Logger.LogInfo("[AI_DEBUG] === Plugin.Awake() STARTING ===");

            // Parse Command-line arguments
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i].Equals("-autoTrack", StringComparison.OrdinalIgnoreCase))
                {
                    autoTrackName = args[i + 1];
                    Logger.LogInfo($"[AI_DEBUG] Auto-track requested via CLI: {autoTrackName}");
                }
                else if (args[i].Equals("-winX", StringComparison.OrdinalIgnoreCase))
                {
                    int.TryParse(args[i + 1], out winPosX);
                }
                else if (args[i].Equals("-winY", StringComparison.OrdinalIgnoreCase))
                {
                    int.TryParse(args[i + 1], out winPosY);
                }
                else if (args[i].Equals("-winW", StringComparison.OrdinalIgnoreCase))
                {
                    int.TryParse(args[i + 1], out winWidth);
                }
                else if (args[i].Equals("-winH", StringComparison.OrdinalIgnoreCase))
                {
                    int.TryParse(args[i + 1], out winHeight);
                }
                else if (args[i].Equals("-aiPortOffset", StringComparison.OrdinalIgnoreCase))
                {
                    if (int.TryParse(args[i + 1], out int offset))
                    {
                        instanceIndex = (offset / 10) + 1;
                    }
                }
            }

            if (winPosX >= 0 || args.Any(a => a.Equals("-windowed", StringComparison.OrdinalIgnoreCase)))
            {
                StartCoroutine(EnforceWindowLayoutCoroutine());
            }

            harmony = new Harmony(MyPluginInfo.PLUGIN_GUID);
            harmony.PatchAll();

            EnableAi = Config.Bind<bool>("AI", "Enable AI control", false);
            GameSpeed = Config.Bind<float>("AI", "Game Speed Multiplier", 1.0f);
            ShowGhostPath = Config.Bind<bool>("Visuals", "Show GTR Ghost Path", true);
            TelemetryPort = Config.Bind<int>("Network", "Telemetry Port", 9090);
            InputPort = Config.Bind<int>("Network", "Input Port", 9091);
            PointsTcpPort = Config.Bind<int>("Network", "Ghost Points TCP Port", 9092);

            ShowCpHomingLine = Config.Bind<bool>("Visuals", "Show CP Homing Line", true);
            CpHomingLineWidth = Config.Bind<float>("Visuals", "CP Homing Line Width", 0.20f);
            ShowLidarRays = Config.Bind<bool>("Visuals", "Show Road-Aligned LIDAR Rays", true, "Renders visible road-aligned obstacle avoidance LIDAR beams");

            ShowHud = Config.Bind<bool>("HUD", "Show AI HUD", true, "Show the in-game Zeepkist AI HUD overlay");
            HudScale = Config.Bind<float>("HUD", "HUD Scale", 1.5f, "Scale multiplier for the AI HUD (e.g. 1.0 = default, 1.5 = 150%, 2.0 = 200%, range 0.5 - 4.0)");
            HudPosX = Config.Bind<float>("HUD", "HUD Position X", 15f, "HUD horizontal offset from left edge in pixels");
            HudPosY = Config.Bind<float>("HUD", "HUD Position Y", 15f, "HUD vertical offset from top edge in pixels");
            ShowRaceTimer = Config.Bind<bool>("HUD", "Show Race Timer", true, "Show live Race Time and Author Time in the AI HUD");

            gtrClient = new GtrClient.GtrClient(Logger);

            SceneManager.sceneLoaded += OnSceneLoaded;

            RacingApi.PassedCheckpoint += (time) => {
                checkpointReached = true;
            };

            RacingApi.PlayerSpawned += () => {
                Interlocked.Increment(ref spawnCount);
                isRoundActive = true;
                nextCheckpointIndex = 0;
                InitializeCheckpoints();
                if (visualizer == null) {
                    GameObject vizObj = new GameObject("AI_GhostVisualizer");
                    visualizer = vizObj.AddComponent<GhostVisualizer>();
                }
                if (targetVisualizer == null) {
                    GameObject targetObj = new GameObject("AI_TargetVisualizer");
                    targetVisualizer = targetObj.AddComponent<TargetVisualizer>();
                }
                if (homingVisualizer == null) {
                    GameObject homingObj = new GameObject("AI_CheckpointHomingVisualizer");
                    homingVisualizer = homingObj.AddComponent<CheckpointHomingVisualizer>();
                }
                if (lidarVisualizer == null) {
                    GameObject lidarObj = new GameObject("AI_LidarVisualizer");
                    lidarVisualizer = lidarObj.AddComponent<LidarVisualizer>();
                }

                UnityMainThreadDispatcher.Instance().Enqueue(() => {
                    try {
                        if (PlayerManager.Instance?.currentMaster?.carSetups != null && PlayerManager.Instance.currentMaster.carSetups.Count > 0) {
                            playerCar = PlayerManager.Instance.currentMaster.carSetups.First().cc;
                            staticLogger.LogInfo($"[AI_DEBUG] PlayerSpawned (Spawn #{spawnCount}): Resolved playerCar successfully.");
                        } else {
                            staticLogger.LogWarning($"[AI_DEBUG] PlayerSpawned: carSetups is empty!");
                        }
                    } catch (Exception ex) {
                        staticLogger.LogError($"[AI_DEBUG] PlayerSpawned: Exception resolving playerCar: {ex.Message}");
                    }
                });

                string newHash = LevelApi.CurrentHash ?? LevelApi.CurrentLevel.UID;
                if (newHash != currentLevelHash)
                {
                    trackTries = 1;
                }
                else
                {
                    trackTries++;
                }
                lastResetReason = "None";
                currentLevelHash = newHash;
                isRewardFrozen = false;
                raceStartTime = Time.time;
                frozenRaceTime = 0f;
                isRaceTimerFrozen = false;
                try { currentAuthorTime = LevelApi.CurrentLevel != null ? LevelApi.CurrentLevel.TimeAuthor : 0f; } catch { currentAuthorTime = 0f; }
                
                if (EnableAi.Value)
                {
                    TriggerGhostFetch();
                }
            };

            RacingApi.Crashed += (reason) => { 
                playerCar = null; 
                isRoundActive = false; 
                isRewardFrozen = true; 
                lastFrozenReward = CurrentInput != null ? CurrentInput.Reward : 0f;
                frozenRaceTime = raceStartTime >= 0f ? Mathf.Max(0f, Time.time - raceStartTime) : 0f;
                isRaceTimerFrozen = true;
                lastResetReason = "Crashed: " + reason; 
            };
            RacingApi.CrossedFinishLine += (time) => { 
                float authorTime = 0f;
                try { authorTime = LevelApi.CurrentLevel != null ? LevelApi.CurrentLevel.TimeAuthor : 0f; } catch { }
                currentAuthorTime = authorTime;
                bool beatAuthor = authorTime > 0f && time <= authorTime;
                staticLogger?.LogInfo($"[AI_DEBUG] RacingApi.CrossedFinishLine FIRED! Time={time:F3}s");
                staticLogger?.LogInfo($"[AI_FINISH] Level={currentLevelHash} Time={time:F3}s AuthorTime={authorTime:F3}s BeatAuthor={beatAuthor}");
                playerCar = null; 
                isRoundActive = false; 
                isRewardFrozen = true; 
                lastFrozenReward = CurrentInput != null ? CurrentInput.Reward : 0f;
                frozenRaceTime = time;
                isRaceTimerFrozen = true;
                lastResetReason = "Finished"; 
            };
            RacingApi.WheelBroken += () => { 
                playerCar = null; 
                isRoundActive = false; 
                isRewardFrozen = true; 
                lastFrozenReward = CurrentInput != null ? CurrentInput.Reward : 0f;
                frozenRaceTime = raceStartTime >= 0f ? Mathf.Max(0f, Time.time - raceStartTime) : 0f;
                isRaceTimerFrozen = true;
                lastResetReason = "Wheel Broken"; 
            };

            SetupNetwork();
            Logger.LogInfo($"[AI_DEBUG] Plugin fully initialized!");
        }

        private void OnSceneLoaded(Scene scene, LoadSceneMode mode)
        {
            Logger.LogInfo($"[AI_SCENE] Scene Loaded: '{scene.name}' (BuildIndex: {scene.buildIndex})");
            if (scene.name == "GameScene")
            {
                isSwitchingTrack = false;
            }
            if (!hasAutoLoaded && !string.IsNullOrEmpty(autoTrackName) && (scene.name.IndexOf("menu", StringComparison.OrdinalIgnoreCase) >= 0 || scene.name.IndexOf("main", StringComparison.OrdinalIgnoreCase) >= 0))
            {
                hasAutoLoaded = true;
                Logger.LogInfo($"[AI_AUTO] Detected Menu Scene '{scene.name}'. Auto-loading track '{autoTrackName}' in 1.5s...");
                StartCoroutine(AutoLoadTrackCoroutine(autoTrackName));
            }
        }

        private System.Collections.IEnumerator AutoLoadTrackCoroutine(string track)
        {
            EnableAi.Value = true;
            Logger.LogInfo($"[AI_AUTO] Initiating auto-load for track: '{track}'");

            if (SceneManager.GetActiveScene().name == "GameScene")
            {
                Logger.LogInfo("[AI_SWITCH] Bouncing through '3D_MainMenu' to cleanly unload previous GameScene...");
                SceneManager.LoadScene("3D_MainMenu");
                for (int w = 0; w < 30; w++)
                {
                    yield return new WaitForSeconds(0.1f);
                    if (SceneManager.GetActiveScene().name == "3D_MainMenu") break;
                }
                yield return Resources.UnloadUnusedAssets();
                GC.Collect();
                yield return new WaitForSeconds(0.25f);
            }

            LevelScriptableObject targetLevel = null;

            // Retry for up to 10 seconds to allow LevelManager to populate
            for (int attempt = 0; attempt < 20; attempt++)
            {
                yield return new WaitForSeconds(0.5f);

                if (LevelManager.Instance != null)
                {
                    LevelManager.Instance.TryGetLevel(track, out targetLevel);
                    if (targetLevel == null)
                    {
                        var all = LevelManager.Instance.GetAllLevels();
                        if (all != null)
                        {
                            targetLevel = all.FirstOrDefault(l => l != null && (
                                string.Equals(l.UID, track, StringComparison.OrdinalIgnoreCase) ||
                                string.Equals(l.name, track, StringComparison.OrdinalIgnoreCase) ||
                                string.Equals(l.Name, track, StringComparison.OrdinalIgnoreCase)));
                        }
                    }
                }

                if (targetLevel == null && PlayerManager.Instance?.allAdventureLevelsSO?.Levels != null)
                {
                    targetLevel = PlayerManager.Instance.allAdventureLevelsSO.Levels.FirstOrDefault(l => l != null && (
                        string.Equals(l.UID, track, StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(l.name, track, StringComparison.OrdinalIgnoreCase) ||
                        string.Equals(l.Name, track, StringComparison.OrdinalIgnoreCase)));
                }

                if (targetLevel != null) break;
            }

            try
            {
                var advLevels = PlayerManager.Instance?.allAdventureLevelsSO?.Levels;
                if (advLevels != null)
                {
                    foreach (var lvl in advLevels.Where(l => l != null).OrderBy(l => l.UID))
                    {
                        Logger.LogInfo($"[AI_ADV_LIST] UID={lvl.UID} Name='{lvl.Name}' AuthorTime={lvl.TimeAuthor:F3}s GoldTime={lvl.TimeGold:F3}s");
                    }
                }
            }
            catch { }

            try
            {
                if (targetLevel != null)
                {
                    Logger.LogInfo($"[AI_AUTO] Resolved level '{targetLevel.Name}' (UID: {targetLevel.UID}). Preparing GlobalLevel and loading GameScene...");

                    var selectMenus = Resources.FindObjectsOfTypeAll<SelectNextLevelMenu>();
                    foreach (var m in selectMenus)
                    {
                        if (m != null && m.GlobalLevel != null)
                        {
                            m.GlobalLevel.Copy(targetLevel);
                        }
                    }

                    var allSOs = Resources.FindObjectsOfTypeAll<LevelScriptableObject>();
                    foreach (var so in allSOs)
                    {
                        if (so != null && (so.name == "GlobalLevel" || so.name.Contains("Global")))
                        {
                            so.Copy(targetLevel);
                        }
                    }

                    if (targetLevel is AdventureLevelScriptableObject adv)
                    {
                        if (PlayerManager.Instance != null) PlayerManager.Instance.adventureSelectedLevel = adv;
                    }
                    else if (PlayerManager.Instance != null)
                    {
                        PlayerManager.Instance.adventureSelectedLevel = null;
                    }

                    SceneManager.LoadScene("GameScene");
                    Logger.LogInfo("[AI_AUTO] SceneManager.LoadScene('GameScene') called successfully!");
                }
                else
                {
                    isSwitchingTrack = false;
                    Logger.LogWarning($"[AI_AUTO] Could not resolve level for '{track}' after 10 seconds.");
                }
            }
            catch (Exception ex)
            {
                isSwitchingTrack = false;
                Logger.LogError($"[AI_AUTO] Failed to auto-load track '{track}': {ex.Message}");
            }
        }

        private System.Collections.IEnumerator EnforceWindowLayoutCoroutine()
        {
            yield return new WaitForSeconds(0.5f);
            try
            {
                if (Screen.fullScreen || Screen.width != winWidth || Screen.height != winHeight)
                {
                    Screen.SetResolution(winWidth, winHeight, FullScreenMode.Windowed);
                }
            }
            catch { }

            for (int i = 0; i < 15; i++)
            {
                yield return new WaitForSeconds(0.25f);
                try
                {
                    IntPtr hwnd = System.Diagnostics.Process.GetCurrentProcess().MainWindowHandle;
                    if (hwnd != IntPtr.Zero)
                    {
                        SetWindowText(hwnd, $"Zeepkist #{instanceIndex}");
                        if (winPosX >= 0 && winPosY >= 0)
                        {
                            SetWindowPos(hwnd, IntPtr.Zero, winPosX, winPosY, winWidth, winHeight, 0x0040);
                        }
                    }
                }
                catch { }
            }
        }

        private static string GetGhostCachePath(string hash)
        {
            string dir = Path.Combine(BepInEx.Paths.PluginPath, "ai", "ghost_cache");
            if (!Directory.Exists(dir)) Directory.CreateDirectory(dir);
            string safe = string.Concat(hash.Select(c => char.IsLetterOrDigit(c) || c == '_' || c == '-' ? c : '_'));
            return Path.Combine(dir, safe + ".json");
        }

        private static async Task FetchAndProcessGhost(string hash)
        {
            if (hash == "Unknown") return;
            try {
                // 1. Check permanent local disk cache first (eliminates GTR API rate-limits & speeds up switching!)
                string cachePath = GetGhostCachePath(hash);
                if (File.Exists(cachePath)) {
                    try {
                        byte[] cachedBytes = File.ReadAllBytes(cachePath);
                        if (cachedBytes != null && cachedBytes.Length > 200) {
                            var obj = Newtonsoft.Json.Linq.JObject.Parse(Encoding.UTF8.GetString(cachedBytes));
                            var jFrames = obj["Frames"] as Newtonsoft.Json.Linq.JArray;
                            if (jFrames != null && jFrames.Count > 10) {
                                var diskFrames = new List<GhostFrame>(jFrames.Count);
                                foreach (var jf in jFrames) {
                                    var p = jf["p"];
                                    var r = jf["r"];
                                    diskFrames.Add(new GhostFrame {
                                        Time = (float)(jf["t"] ?? 0f),
                                        Position = new Vector3((float)p[0], (float)p[1], (float)p[2]),
                                        Rotation = new Quaternion((float)r[0], (float)r[1], (float)r[2], (float)r[3]),
                                        Speed = (float)(jf["s"] ?? 0f),
                                        ArmsUp = (bool)(jf["a"] ?? false),
                                        Braking = (bool)(jf["b"] ?? false),
                                    });
                                }
                                cachedFrames = diskFrames;
                                cachedHash = hash;
                                lock (ghostLock) { currentGhostBinary = cachedBytes; ghostReady = true; }
                                staticLogger?.LogInfo($"[AI_CACHE] Loaded cached ghost+corridor for '{hash}' from disk ({diskFrames.Count} pts, 0 GTR API calls).");
                                UnityMainThreadDispatcher.Instance().Enqueue(() => {
                                    try {
                                        if (visualizer != null && ShowGhostPath.Value) {
                                            visualizer.UpdateLine(diskFrames.Select(f => f.Position).ToList());
                                        }
                                        InitializeCheckpoints();
                                    } catch { }
                                });
                                return;
                            }
                        }
                    } catch (Exception cex) {
                        staticLogger?.LogWarning($"[AI_CACHE] Cache read failed for {hash}, falling back to GTR API: {cex.Message}");
                    }
                }

                List<string> urls = null;
                for (int attempt = 0; attempt < 3; attempt++) {
                    urls = await gtrClient.GetMultiPercentileGhostUrls(hash);
                    if (urls != null && urls.Count > 0) break;
                    if (attempt < 2) {
                        staticLogger?.LogWarning($"[AI_DEBUG] GTR returned no ghost URLs for {hash} (attempt {attempt+1}/3); backing off 4s...");
                        await Task.Delay(4000);
                    }
                }
                if (urls == null || urls.Count == 0) {
                    staticLogger?.LogError($"[AI_DEBUG] No ghost URLs found for {hash}. AI tracking will be disabled.");
                    return;
                }

                staticLogger?.LogInfo($"[AI_DEBUG] Downloading primary (median) ghost: {urls[0]}");
                List<GhostFrame> frames = await gtrClient.DownloadAndParseGhost(urls[0]);
                if (frames == null || frames.Count == 0) {
                    staticLogger?.LogError("[AI_DEBUG] Primary ghost parsing failed.");
                    return;
                }

                List<List<GhostFrame>> altGhosts = new List<List<GhostFrame>>();
                for (int u = 1; u < urls.Count; u++) {
                    try {
                        var altFrames = await gtrClient.DownloadAndParseGhost(urls[u]);
                        if (altFrames != null && altFrames.Count > 10) {
                            altGhosts.Add(altFrames);
                        }
                    } catch { }
                }

                cachedFrames = frames;
                cachedAltGhosts = altGhosts;
                cachedHash = hash;
                staticLogger?.LogInfo($"[AI_DEBUG] Processed primary ghost ({frames.Count} pts) + {altGhosts.Count} alternate percentile ghosts.");

                // Enqueue on Unity Main Thread to run Physics Corridor Sweep and update visualizers
                UnityMainThreadDispatcher.Instance().Enqueue(() => {
                    try {
                        if (visualizer != null && ShowGhostPath.Value) {
                            visualizer.UpdateLine(frames.Select(f => f.Position).ToList());
                        }
                        InitializeCheckpoints();
                        var corridorBounds = ScanTrackCorridor(frames);
                        PrepareGhostBinary(frames, altGhosts, corridorBounds, hash);
                        staticLogger?.LogInfo($"[AI_DEBUG] Corridor sweep complete & ghostReady is now TRUE ({corridorBounds.Count} corridor slices).");
                    } catch (Exception ex) {
                        staticLogger?.LogError($"[AI_DEBUG] Error in main-thread corridor sweep: {ex.Message}");
                        PrepareGhostBinary(frames, altGhosts, null, hash);
                    }
                });
            } catch (Exception ex) {
                staticLogger?.LogError($"[AI_DEBUG] Critical error in FetchAndProcessGhost: {ex.Message}");
            }
        }

        private static void TriggerGhostFetch()
        {
            string newHash = LevelApi.CurrentHash ?? LevelApi.CurrentLevel?.UID ?? "Unknown";
            if (newHash != "Unknown" && (newHash != cachedHash || cachedFrames == null)) {
                staticLogger?.LogInfo($"[AI_DEBUG] Triggering ghost fetch for {newHash}...");
                cachedHash = newHash;
                ghostLoaded = false;
                lock (ghostLock) { ghostReady = false; currentGhostBinary = null; }
                cachedFrames = null;
                cachedAltGhosts = null;
                Task.Run(() => FetchAndProcessGhost(cachedHash));
            } else if (visualizer != null && ShowGhostPath.Value && cachedFrames != null) {
                visualizer.UpdateLine(cachedFrames.Select(f => f.Position).ToList());
            }
        }

        private void SetupNetwork()
        {
            try {
                // Support multi-instance command-line argument: -aiPortOffset 10
                int portOffset = 0;
                string[] args = Environment.GetCommandLineArgs();
                for (int i = 0; i < args.Length - 1; i++) {
                    if (args[i].Equals("-aiPortOffset", StringComparison.OrdinalIgnoreCase)) {
                        int.TryParse(args[i + 1], out portOffset);
                        break;
                    }
                }

                int telemPort = TelemetryPort.Value + portOffset;
                int inPort = InputPort.Value + portOffset;
                int ptsPort = PointsTcpPort.Value + portOffset;

                telemetryClient = new UdpClient();
                telemetryClient.Client.SendBufferSize = 65536;
                telemetryEndPoint = new IPEndPoint(IPAddress.Parse("127.0.0.1"), telemPort);

                inputServer = new UdpClient(inPort);
                inputServer.Client.ReceiveBufferSize = 65536;
                inputEndPoint = new IPEndPoint(IPAddress.Any, inPort);
                
                Thread receiveThread = new Thread(InputReceiverLoop);
                receiveThread.IsBackground = true;
                receiveThread.Start();

                pointsTcpListener = new TcpListener(IPAddress.Any, ptsPort);
                pointsTcpListener.Start();
                Logger.LogInfo($"[AI_DEBUG] Network initialized (Telemetry: {telemPort}, Input: {inPort}, Points: {ptsPort})");
                
                Task.Run(async () => {
                    while (!isShuttingDown) {
                        try {
                            if (pointsTcpListener == null || isShuttingDown) break;
                            using (TcpClient client = await pointsTcpListener.AcceptTcpClientAsync())
                            using (NetworkStream stream = client.GetStream()) {
                                byte[] dataToSend = null;
                                lock (ghostLock) { dataToSend = currentGhostBinary; }
                                if (dataToSend == null) {
                                    staticLogger?.LogInfo("[AI_DEBUG] Python connected to TCP port; waiting for main-thread ghost preparation...");
                                    for (int wait = 0; wait < 40; wait++) {
                                        if (isShuttingDown) break;
                                        if (!isSwitchingTrack) {
                                            pendingGhostFetch = true;
                                        }
                                        await Task.Delay(250);
                                        lock (ghostLock) { dataToSend = currentGhostBinary; }
                                        if (dataToSend != null) break;
                                    }
                                }

                                if (dataToSend != null && !isShuttingDown) {
                                    byte[] sizeBytes = BitConverter.GetBytes(dataToSend.Length);
                                    await stream.WriteAsync(sizeBytes, 0, 4);
                                    await stream.WriteAsync(dataToSend, 0, dataToSend.Length);
                                    staticLogger?.LogInfo($"[AI_DEBUG] Sent {dataToSend.Length} bytes to Python via TCP.");
                                    ghostLoaded = true;
                                } else if (!isShuttingDown) {
                                    staticLogger?.LogWarning("[AI_DEBUG] Python connected but ghost data could not be prepared.");
                                }
                            }
                        } catch (ObjectDisposedException) {
                            break;
                        } catch (Exception ex) {
                            if (isShuttingDown) break;
                            staticLogger?.LogError($"[AI_DEBUG] TCP Server Loop Error: {ex.Message}");
                            await Task.Delay(1000);
                        }
                    }
                });
            } catch (Exception ex) { Logger.LogError($"AI Network Setup Error: {ex.Message}"); }
        }

        private static bool IsAiActive()
        {
            return EnableAi.Value && (DateTime.Now - lastInputTime).TotalSeconds <= 30.0;
        }

        private static string FormatRaceTime(float seconds)
        {
            if (seconds < 0f) seconds = 0f;
            int mins = (int)(seconds / 60f);
            float secs = seconds - (mins * 60f);
            return $"{mins:00}:{secs:00.000}";
        }

        private void OnGUI()
        {
            if (!EnableAi.Value || (ShowHud != null && !ShowHud.Value)) return;

            float scale = HudScale != null ? Mathf.Clamp(HudScale.Value, 0.5f, 4.0f) : 1.5f;
            float posX = HudPosX != null ? HudPosX.Value : 15f;
            float posY = HudPosY != null ? HudPosY.Value : 15f;
            bool showTimer = ShowRaceTimer == null || ShowRaceTimer.Value;

            Matrix4x4 prevMatrix = GUI.matrix;
            try
            {
                GUI.matrix = Matrix4x4.TRS(new Vector3(posX, posY, 0f), Quaternion.identity, new Vector3(scale, scale, 1f));
                GUI.color = Color.white;

                float boxWidth = 290f;
                float boxHeight = showTimer ? 162f : 134f;
                GUI.Box(new Rect(0, 0, boxWidth, boxHeight), "=== Zeepkist AI HUD ===");

                float y = 24f;
                bool active = IsAiActive();
                string statusStr = !active
                    ? "<color=yellow>STANDBY / MANUAL</color>"
                    : (isPhysicsPaused ? "<color=cyan>AI OPTIMIZING (PAUSED)</color>" : "<color=green>AI ACTIVE</color>");
                GUI.Label(new Rect(10, y, boxWidth - 20f, 20), $"Status: {statusStr}");
                y += 20f;

                GUI.Label(new Rect(10, y, boxWidth - 20f, 20), $"Track: {currentLevelHash} | Tries: {trackTries} | {Time.timeScale:F1}x");
                y += 20f;

                if (showTimer)
                {
                    float displayTime = isRaceTimerFrozen
                        ? frozenRaceTime
                        : (raceStartTime >= 0f && isRoundActive ? Mathf.Max(0f, Time.time - raceStartTime) : 0f);
                    string timeColor = (currentAuthorTime > 0f && displayTime > currentAuthorTime) ? "#FF5555" : "#00FF99";
                    string atPart = currentAuthorTime > 0f ? $"  <color=#D8B4FE>AT {FormatRaceTime(currentAuthorTime)}</color>" : "";
                    string timerTag = isRaceTimerFrozen && lastResetReason == "Finished" ? " (FIN)" : "";
                    GUI.Label(new Rect(10, y, boxWidth - 20f, 22), $"<b>Time: <color={timeColor}>{FormatRaceTime(displayTime)}</color>{timerTag}</b>{atPart}");
                    y += 24f;
                }

                float displayReward = isRewardFrozen ? lastFrozenReward : (CurrentInput != null ? CurrentInput.Reward : 0f);
                string rewardColor = displayReward >= 0 ? "<color=#00FF66>" : "<color=#FF4444>";
                string rewardLabel = isRewardFrozen ? "Reward (FINAL)" : "Reward";
                GUI.Label(new Rect(10, y, boxWidth - 20f, 20), $"{rewardLabel}: {rewardColor}{displayReward:+0.0;-0.0;0.0}</color>");
                y += 20f;

                float steer = CurrentInput != null ? CurrentInput.Steering : 0f;
                float brake = CurrentInput != null ? CurrentInput.Brake : 0f;
                float arms = CurrentInput != null ? CurrentInput.ArmsUp : 0f;

                GUI.Label(new Rect(10, y, boxWidth - 20f, 20), $"Steer: {steer:+0.00;-0.00; 0.00} | Brake: {brake:F2} | Arms: {arms:F2}");
                y += 20f;

                int barLen = 18;
                int steerPos = Mathf.Clamp((int)((steer + 1f) * 0.5f * barLen), 0, barLen);
                char[] bar = new string('-', barLen).ToCharArray();
                bar[barLen / 2] = '|';
                bar[steerPos] = 'O';
                GUI.Label(new Rect(10, y, boxWidth - 20f, 20), $"[{new string(bar)}]");
            }
            finally
            {
                GUI.matrix = prevMatrix;
            }
        }

        private static void InputReceiverLoop()
        {
            IPEndPoint remoteEP = new IPEndPoint(IPAddress.Any, InputPort.Value);
            staticLogger?.LogInfo($"[AI_DEBUG] Dedicated Input Receiver Thread started on port {InputPort.Value}");
            
            while (!isShuttingDown)
            {
                try
                {
                    if (inputServer == null || isShuttingDown)
                    {
                        break;
                    }
                    
                    byte[] bytes = inputServer.Receive(ref remoteEP);
                    if (bytes != null && bytes.Length >= 18 && !isShuttingDown)
                    {
                        lastInputTime = DateTime.Now;
                        using (MemoryStream ms = new MemoryStream(bytes))
                        using (BinaryReader reader = new BinaryReader(ms))
                        {
                            float steer = reader.ReadSingle();
                            float brake = reader.ReadSingle();
                            float arms = reader.ReadSingle();
                            bool reset = reader.ReadBoolean();
                            bool reqGhost = reader.ReadBoolean();
                            int spawnIdx = reader.ReadInt32();

                            CurrentInput.Steering = steer;
                            CurrentInput.Brake = brake;
                            CurrentInput.ArmsUp = arms;
                            // Latch reset so subsequent step packets cannot overwrite an unconsumed reset before FixedUpdate ticks
                            if (reset)
                            {
                                pendingReset = true;
                                CurrentInput.Reset = true;
                            }
                            CurrentInput.RequestGhost = reqGhost;
                            CurrentInput.SpawnIndex = spawnIdx;
                            
                            if (reqGhost && !isShuttingDown)
                            {
                                TriggerGhostFetch();
                            }
                            
                            inputPacketCount++;
                            if (inputPacketCount % 500 == 0)
                            {
                                staticLogger?.LogInfo($"[AI_DEBUG] Recv Input: Steer={steer:F2}, Brake={brake:F2}, Arms={arms:F2}, SpawnIndex={spawnIdx}");
                            }

                            if (bytes.Length > 18)
                            {
                                string json = Encoding.UTF8.GetString(bytes, 18, bytes.Length - 18);
                                var data = JsonConvert.DeserializeObject<JsonInputData>(json);
                                if (data != null)
                                {
                                    lock (targetLock) { latestTargetPositions = data.p; }
                                    CurrentInput.TrainingTime = data.t;
                                    isPhysicsPaused = data.pause;
                                    if (data.speed > 0.1f)
                                    {
                                        float clamped = data.speed < 0.5f ? 0.5f : (data.speed > 4.0f ? 4.0f : data.speed);
                                        requestedSpeed = clamped;
                                    }
                                    if (!string.IsNullOrEmpty(data.track))
                                    {
                                        pendingTrackLoad = data.track;
                                    }
                                    if (!isRewardFrozen)
                                    {
                                        CurrentInput.Reward = data.rew;
                                    }
                                }
                            }
                        }
                    }
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
                catch (SocketException ex)
                {
                    if (isShuttingDown || ex.SocketErrorCode == SocketError.Interrupted || ex.SocketErrorCode == SocketError.ConnectionReset)
                    {
                        break;
                    }
                    staticLogger?.LogError($"[AI_DEBUG] Input Socket Exception: {ex.Message}");
                    Thread.Sleep(100);
                }
                catch (Exception ex)
                {
                    if (isShuttingDown) break;
                    staticLogger?.LogError($"[AI_DEBUG] Input Receiver Thread error: {ex.Message}");
                    Thread.Sleep(100);
                }
            }
        }

        private void Update()
        {
            if (Input.GetKeyDown(KeyCode.F9)) {
                EnableAi.Value = !EnableAi.Value;
                Logger.LogInfo($"[AI_DEBUG] AI CONTROL: {(EnableAi.Value ? "ENABLED" : "DISABLED")}");
                if (!EnableAi.Value) {
                    isPhysicsPaused = false;
                    Time.timeScale = 1.0f;
                } else {
                    TriggerGhostFetch();
                }
            }

            if (EnableAi.Value && Input.GetKeyDown(KeyCode.F10)) {
                if (GameSpeed.Value == 1.0f) GameSpeed.Value = 1.5f;
                else if (GameSpeed.Value == 1.5f) GameSpeed.Value = 2.0f;
                else if (GameSpeed.Value == 2.0f) GameSpeed.Value = 3.0f;
                else GameSpeed.Value = 1.0f;
                Logger.LogInfo($"[AI_DEBUG] GAME SPEED: {GameSpeed.Value}x");
            }

            if (pendingTrackLoad != null) {
                string nextTrack = pendingTrackLoad;
                pendingTrackLoad = null;
                isSwitchingTrack = true;
                pendingGhostFetch = false;
                isPhysicsPaused = false;
                Time.timeScale = 1.0f;
                lock (ghostLock) {
                    currentGhostBinary = null;
                    ghostLoaded = false;
                    ghostReady = false;
                }
                cachedFrames = null;
                cachedAltGhosts = null;
                cachedHash = "";
                Logger.LogInfo($"[AI_SWITCH] Switching in-game track to '{nextTrack}' via UDP command...");
                StartCoroutine(AutoLoadTrackCoroutine(nextTrack));
            }

            if (pendingGhostFetch && !isSwitchingTrack) {
                pendingGhostFetch = false;
                byte[] existing = null;
                lock (ghostLock) { existing = currentGhostBinary; }
                if (existing == null) {
                    TriggerGhostFetch();
                }
            }

            if (EnableAi.Value) {
                bool alive = (DateTime.Now - lastInputTime).TotalSeconds <= 30.0;
                float targetSpeed = (requestedSpeed > 0.1f) ? requestedSpeed : GameSpeed.Value;
                if (isPhysicsPaused && alive) {
                    if (Time.timeScale != 0f) Time.timeScale = 0f;
                } else {
                    if (Time.timeScale != targetSpeed) Time.timeScale = targetSpeed;
                }
            }

            if (latestTargetPositions != null && targetVisualizer != null) {
                float[][] posToUpdate = null;
                lock (targetLock) { posToUpdate = latestTargetPositions; latestTargetPositions = null; }
                if (posToUpdate != null) targetVisualizer.UpdateTargets(posToUpdate);
            }
        }


        private void FixedUpdate()
        {
            if (!EnableAi.Value) {
                if (Time.timeScale != 1.0f) Time.timeScale = 1.0f;
                return;
            }

            bool isDisconnected = (DateTime.Now - lastInputTime).TotalSeconds > 30.0;
            if (isPhysicsPaused && !isDisconnected) {
                if (Time.timeScale != 0f) Time.timeScale = 0f;
                return;
            }

            float fixedTargetSpeed = (requestedSpeed > 0.1f) ? requestedSpeed : GameSpeed.Value;
            if (Time.timeScale != fixedTargetSpeed) {
                Time.timeScale = fixedTargetSpeed;
            }

            if ((pendingReset || (CurrentInput != null && CurrentInput.Reset)) && !isDisconnected) {
                if (PlayerManager.Instance?.currentMaster != null) {
                    pendingReset = false;
                    if (CurrentInput != null) CurrentInput.Reset = false;
                    playerCar = null;
                    isRoundActive = false;
                    PlayerManager.Instance.currentMaster.RestartLevel();
                }
            }

            // Self-healing: Resolve playerCar if null or destroyed
            if (!pendingReset && (playerCar == null || playerCar.gameObject == null)) {
                try {
                    if (PlayerManager.Instance?.currentMaster?.carSetups != null && PlayerManager.Instance.currentMaster.carSetups.Count > 0) {
                        var firstCc = PlayerManager.Instance.currentMaster.carSetups.First()?.cc;
                        if (firstCc != null && firstCc.gameObject != null && firstCc.rb != null) {
                            playerCar = firstCc;
                            isRoundActive = true;
                            isRewardFrozen = false;
                        }
                    }
                } catch { }
            }

            UpdateNextCheckpointIndex();
            SendTelemetry();
        }

        private static float CastObstacleDistance(Vector3 origin, Vector3 dir, Vector3 groundNormal, float maxDist, int layerMask, Transform ignoreRoot)
        {
            float minObstacleDist = maxDist;
            RaycastHit[] hits = Physics.SphereCastAll(origin, 0.30f, dir, maxDist, layerMask, QueryTriggerInteraction.Ignore);
            if (hits == null || hits.Length == 0) return maxDist;

            for (int i = 0; i < hits.Length; i++) {
                var h = hits[i];
                if (h.distance < 0.45f) continue;
                if (ignoreRoot != null && h.transform != null && h.transform.IsChildOf(ignoreRoot)) continue;

                // Filter out smooth drivable ramps, banking, and loop transitions (normal within 35 deg of local ground normal)
                float normalAngle = Vector3.Angle(h.normal, groundNormal);
                if (normalAngle < 35.0f) continue;

                if (h.distance < minObstacleDist) {
                    minObstacleDist = h.distance;
                }
            }
            return minObstacleDist;
        }

        private static List<float[]> ScanTrackCorridor(List<GhostFrame> frames)
        {
            List<float[]> bounds = new List<float[]>();
            if (frames == null || frames.Count == 0) return bounds;

            int raycastMask = ~LayerMask.GetMask("Ignore Raycast");
            Transform ignoreRoot = playerCar != null ? playerCar.transform : null;

            for (int i = 0; i < frames.Count; i += 5) {
                Vector3 pos = frames[i].Position;
                Quaternion rot = frames[i].Rotation;
                int nextIdx = Mathf.Min(frames.Count - 1, i + 5);
                Vector3 segVec = frames[nextIdx].Position - pos;
                float segDist = Mathf.Max(2.5f, segVec.magnitude);
                Vector3 fwd = segVec.sqrMagnitude > 0.001f ? segVec.normalized : (rot * Vector3.forward);
                Vector3 up = rot * Vector3.up;

                if (Physics.Raycast(pos + up * 1.2f, -up, out RaycastHit centerGround, 4.0f, raycastMask, QueryTriggerInteraction.Ignore)) {
                    up = centerGround.normal;
                }
                Vector3 right = Vector3.Cross(up, fwd).normalized;
                if (right.sqrMagnitude < 0.001f) right = rot * Vector3.right;

                // Sweep 21 lateral offsets from -5.0m to +5.0m in 0.5m increments
                const int numSamples = 21;
                float[] offsets = new float[numSamples];
                bool[] validLane = new bool[numSamples];
                bool anyRoadDetected = false;
                float checkAhead = Mathf.Clamp(segDist + 3.0f, 5.0f, 12.0f);

                for (int s = 0; s < numSamples; s++) {
                    float d = -5.0f + s * 0.5f;
                    offsets[s] = d;
                    Vector3 sampleOrigin = pos + right * d + up * 0.45f;

                    bool hasRoad = false;
                    if (Physics.Raycast(sampleOrigin + up * 1.0f, -up, out RaycastHit roadHit, 3.5f, raycastMask, QueryTriggerInteraction.Ignore)) {
                        if (Vector3.Angle(roadHit.normal, up) < 48.0f) {
                            hasRoad = true;
                            anyRoadDetected = true;
                        }
                    }

                    float obsDist = CastObstacleDistance(sampleOrigin, fwd, up, checkAhead, raycastMask, ignoreRoot);
                    bool clearAhead = obsDist >= (checkAhead - 0.5f);
                    validLane[s] = hasRoad && clearAhead;
                }

                if (!anyRoadDetected) {
                    // Airborne / jump segment
                    bounds.Add(new float[] { -3.5f, 3.5f, 0.0f });
                    continue;
                }

                // Find best contiguous clear corridor interval [startIdx .. endIdx]
                int bestStart = -1, bestEnd = -1;
                float bestScore = -999f;
                int curStart = -1;

                for (int s = 0; s <= numSamples; s++) {
                    if (s < numSamples && validLane[s]) {
                        if (curStart < 0) curStart = s;
                    } else {
                        if (curStart >= 0) {
                            int curEnd = s - 1;
                            float leftM = offsets[curStart];
                            float rightM = offsets[curEnd];
                            float width = rightM - leftM;
                            float distFromZero = (leftM <= 0f && rightM >= 0f) ? 0f : Mathf.Min(Mathf.Abs(leftM), Mathf.Abs(rightM));
                            // Prefer wide intervals that stay close to the ghost reference line
                            float score = width * 2.0f - distFromZero * 1.5f;
                            if (score > bestScore) {
                                bestScore = score;
                                bestStart = curStart;
                                bestEnd = curEnd;
                            }
                            curStart = -1;
                        }
                    }
                }

                if (bestStart >= 0 && bestEnd >= bestStart) {
                    float leftBound = offsets[bestStart];
                    float rightBound = offsets[bestEnd];
                    float margin = Mathf.Min(0.8f, (rightBound - leftBound) * 0.35f);
                    float safeLeft = leftBound + margin;
                    float safeRight = rightBound - margin;
                    float safeOffset = Mathf.Clamp(0.0f, safeLeft, safeRight);
                    bounds.Add(new float[] {
                        (float)Math.Round(leftBound, 2),
                        (float)Math.Round(rightBound, 2),
                        (float)Math.Round(safeOffset, 2)
                    });
                } else {
                    bounds.Add(new float[] { -2.5f, 2.5f, 0.0f });
                }
            }
            return bounds;
        }

        private void SendTelemetry()
        {
            try {
                using (MemoryStream ms = new MemoryStream())
                using (BinaryWriter writer = new BinaryWriter(ms)) {
                    if (playerCar != null && playerCar.gameObject != null && playerCar.rb != null && !pendingReset && (CurrentInput == null || !CurrentInput.Reset)) {
                        // Check FINISH first so crossing the finish line is NEVER misclassified as a crash!
                        bool hasFinished = (lastResetReason == "Finished")
                            || (PlayerManager.Instance?.currentMaster != null && PlayerManager.Instance.currentMaster.HasSomeoneFinished());

                        if (hasFinished) {
                            staticLogger?.LogInfo("[AI_DEBUG] RACE FINISHED! Crossed finish line cleanly.");
                            playerCar = null;
                            isRoundActive = false;
                            isRewardFrozen = true;
                            lastFrozenReward = CurrentInput != null ? CurrentInput.Reward : 0f;
                            lastResetReason = "Finished";
                        } else {
                            // Direct physics-tick check for driver death OR ANY broken/missing wheel
                            bool isDead = playerCar.GetDead() || (playerCar.damageDuge != null && playerCar.damageDuge.isdead);
                            bool anyWheelDead = playerCar.GetAmountOfWheels() < 4
                                || (playerCar.damageWheels != null && playerCar.damageWheels.Any(w => w != null && (w.isdead || w.GetDead())));

                            if (isDead || anyWheelDead) {
                                string deathReason = isDead
                                    ? ("Crashed: " + (string.IsNullOrEmpty(playerCar.damageDuge?.currentDeathReason) ? "Dead" : playerCar.damageDuge.currentDeathReason))
                                    : "Wheel Broken";
                                staticLogger?.LogInfo($"[AI_DEBUG] Immediate termination triggered: {deathReason}");
                                playerCar = null;
                                isRoundActive = false;
                                isRewardFrozen = true;
                                lastFrozenReward = CurrentInput != null ? CurrentInput.Reward : 0f;
                                lastResetReason = deathReason;
                            }
                        }
                    }
                    if (playerCar != null && playerCar.gameObject != null && playerCar.rb != null && !pendingReset && (CurrentInput == null || !CurrentInput.Reset)) {
                        var transform = playerCar.transform;
                        
                        bool isSlipping = false;
                        float friction = 0.0f;
                        bool isGrounded = false;
                        if (playerCar.wheels != null) {
                            isSlipping = playerCar.wheels.Any(x => x != null && x.IsGrounded() && x.IsSlipping());
                            var grounded = playerCar.wheels.FirstOrDefault(x => x != null && x.IsGrounded());
                            if (grounded != null) {
                                isGrounded = true;
                                friction = 1.0f;
                                if (grounded.GetCurrentSurface()?.physics != null)
                                    friction = grounded.GetCurrentSurface().physics.frictionFront;
                            }
                        }

                        // Ground Normal Sensor (aligned to car down so loops and steep banking work accurately)
                        Vector3 groundNormal = transform.up;
                        if (Physics.Raycast(transform.position + transform.up * 0.5f, -transform.up, out RaycastHit groundHit, 3.5f)) {
                            groundNormal = groundHit.normal;
                        } else if (Physics.Raycast(transform.position + Vector3.up * 0.5f, Vector3.down, out RaycastHit worldGroundHit, 3.5f)) {
                            groundNormal = worldGroundHit.normal;
                        }

                        // Checkpoint Direction and Relative Position
                        Vector3 nextCpDir = transform.forward;
                        Vector3 relCpPos = Vector3.zero;
                        
                        Vector3 targetPos = Vector3.zero;
                        bool hasTarget = false;

                        if (nextCheckpointIndex < currentCheckpoints.Count && currentCheckpoints[nextCheckpointIndex] != null) {
                            targetPos = currentCheckpoints[nextCheckpointIndex].transform.position;
                            hasTarget = true;
                        } else if (currentFinish != null) {
                            targetPos = currentFinish.transform.position;
                            hasTarget = true;
                        }

                        if (hasTarget) {
                            nextCpDir = (targetPos - transform.position).normalized;
                            relCpPos = transform.InverseTransformPoint(targetPos);
                            
                            if (homingVisualizer != null) {
                                homingVisualizer.UpdateHoming(transform.position + transform.up * 1.0f, targetPos);
                            }
                        }

                        writer.Write(Time.time);
                        writer.Write(transform.position.x); writer.Write(transform.position.y); writer.Write(transform.position.z);
                        writer.Write(transform.rotation.x); writer.Write(transform.rotation.y); writer.Write(transform.rotation.z); writer.Write(transform.rotation.w);
                        writer.Write(playerCar.rb.velocity.x); writer.Write(playerCar.rb.velocity.y); writer.Write(playerCar.rb.velocity.z);
                        writer.Write(playerCar.rb.angularVelocity.x); writer.Write(playerCar.rb.angularVelocity.y); writer.Write(playerCar.rb.angularVelocity.z);
                        writer.Write(playerCar.rb.velocity.magnitude);
                        writer.Write(true); writer.Write(ghostLoaded); writer.Write(ghostReady); writer.Write(checkpointReached);
                        writer.Write(isSlipping);
                        writer.Write(isGrounded);
                        writer.Write(friction);
                        
                        // New Physics Data
                        writer.Write(groundNormal.x); writer.Write(groundNormal.y); writer.Write(groundNormal.z);
                        writer.Write(nextCpDir.x); writer.Write(nextCpDir.y); writer.Write(nextCpDir.z);
                        // Add relative position for the brain
                        writer.Write(relCpPos.x); writer.Write(relCpPos.y); writer.Write(relCpPos.z);

                        writer.Write(currentLevelHash); writer.Write(lastResetReason);

                        // --- 9-BEAM 25m SURFACE-NORMAL FILTERED SPHERECAST ARRAY ---
                        // Blends car velocity heading with spline tangent so obstacle rays see where the car is actually heading
                        Vector3 referenceForward = transform.forward;
                        if (playerCar.rb.velocity.sqrMagnitude > 4.0f) {
                            referenceForward = playerCar.rb.velocity.normalized;
                        } else if (cachedFrames != null && cachedFrames.Count > 1) {
                            int closestIdx = GetClosestGhostFrameIndex(transform.position);
                            int targetIdx = Mathf.Min(cachedFrames.Count - 1, closestIdx + 4);
                            if (targetIdx != closestIdx) {
                                Vector3 splineTan = (cachedFrames[targetIdx].Position - cachedFrames[closestIdx].Position).normalized;
                                if (splineTan.sqrMagnitude > 0.001f) referenceForward = splineTan;
                            }
                        }

                        Vector3 fwdOnGround = Vector3.ProjectOnPlane(referenceForward, groundNormal).normalized;
                        if (fwdOnGround.sqrMagnitude < 0.001f) fwdOnGround = transform.forward;
                        Vector3 lidarOrigin = transform.position + groundNormal * 0.45f;

                        // 9 beams spanning -32 to +32 deg up to 25.0m ahead
                        float[] lidarAngles = new float[] { -32f, -20f, -12f, -5f, 0f, 5f, 12f, 20f, 32f };
                        Vector3[] lidarDirs = new Vector3[9];
                        float[] lidarDists = new float[9];
                        const float LidarMaxDist = 25.0f;
                        int raycastMask = ~LayerMask.GetMask("Ignore Raycast");

                        for (int r = 0; r < 9; r++) {
                            Quaternion rot = Quaternion.AngleAxis(lidarAngles[r], groundNormal);
                            Vector3 dir = rot * fwdOnGround;
                            lidarDirs[r] = dir;
                            lidarDists[r] = CastObstacleDistance(lidarOrigin, dir, groundNormal, LidarMaxDist, raycastMask, transform);
                            writer.Write(lidarDists[r]);
                        }
                        writer.Write(spawnCount);

                        if (lidarVisualizer != null) {
                            lidarVisualizer.UpdateBeams(lidarOrigin, lidarDirs, lidarDists, LidarMaxDist);
                        }

                        checkpointReached = false;
                    } else {
                        writer.Write(Time.time);
                        writer.Write(0f); writer.Write(0f); writer.Write(0f);
                        writer.Write(0f); writer.Write(0f); writer.Write(0f); writer.Write(1f);
                        writer.Write(0f); writer.Write(0f); writer.Write(0f);
                        writer.Write(0f); writer.Write(0f); writer.Write(0f);
                        writer.Write(0f);
                        writer.Write(false); writer.Write(ghostLoaded); writer.Write(ghostReady); writer.Write(false);
                        writer.Write(false);
                        writer.Write(false);
                        writer.Write(1.0f);
                        writer.Write(0f); writer.Write(1f); writer.Write(0f); // Ground Normal Up
                        writer.Write(0f); writer.Write(0f); writer.Write(1f); // CP Forward
                        writer.Write(0f); writer.Write(0f); writer.Write(0f); // CP Rel Pos
                        writer.Write(currentLevelHash); writer.Write(lastResetReason);
                        for (int r = 0; r < 9; r++) {
                            writer.Write(25.0f);
                        }
                        writer.Write(spawnCount);
                    }
                    byte[] bytes = ms.ToArray();
                    try { telemetryClient.Send(bytes, bytes.Length, telemetryEndPoint); } catch { }
                }
            } catch { }
        }



        private static int GetClosestGhostFrameIndex(Vector3 pos)
        {
            if (cachedFrames == null || cachedFrames.Count == 0) return 0;
            int closestIdx = 0;
            float minDist = float.MaxValue;
            for (int i = 0; i < cachedFrames.Count; i++) {
                float dist = Vector3.Distance(cachedFrames[i].Position, pos);
                if (dist < minDist) {
                    minDist = dist;
                    closestIdx = i;
                }
            }
            return closestIdx;
        }

        private static void InitializeCheckpoints()
        {
            try {
                currentCheckpoints.Clear();
                currentFinish = null;

                var allTriggers = UnityEngine.Object.FindObjectsOfType<BlockTriggerFinishOrCheckpoint>();
                if (allTriggers == null || allTriggers.Length == 0) {
                    return;
                }

                List<BlockTriggerFinishOrCheckpoint> cps = new List<BlockTriggerFinishOrCheckpoint>();
                foreach (var trigger in allTriggers) {
                    if (trigger == null) continue;
                    if (trigger.isFinish) {
                        currentFinish = trigger;
                    } else {
                        cps.Add(trigger);
                    }
                }

                if (cachedFrames != null && cachedFrames.Count > 0) {
                    currentCheckpoints = cps.OrderBy(cp => GetClosestGhostFrameIndex(cp.transform.position)).ToList();
                } else {
                    currentCheckpoints = cps;
                }
            } catch { }
        }

        private static void TeleportCar(New_ControlCar car, int index)
        {
            if (car == null || cachedFrames == null || cachedFrames.Count == 0 || index < 0 || index >= cachedFrames.Count) return;
            try {
                var frame = cachedFrames[index];
                
                Vector3 dir = car.transform.forward;
                if (index < cachedFrames.Count - 1) {
                    dir = (cachedFrames[index + 1].Position - frame.Position).normalized;
                } else if (index > 0) {
                    dir = (frame.Position - cachedFrames[index - 1].Position).normalized;
                }
                
                car.rb.isKinematic = true;
                car.transform.position = frame.Position;
                car.transform.rotation = frame.Rotation;
                car.rb.isKinematic = false;
                
                car.rb.velocity = dir * frame.Speed;
                car.rb.angularVelocity = Vector3.zero;
                
                staticLogger.LogInfo($"[AI_DEBUG] Teleported car to index {index}. Position={frame.Position}, Speed={frame.Speed}");
            } catch (Exception ex) {
                staticLogger.LogError($"[AI_DEBUG] Error in TeleportCar: {ex.Message}");
            }
        }

        private static void UpdateNextCheckpointIndex()
        {
            if (playerCar == null || currentCheckpoints == null || currentCheckpoints.Count == 0) return;
            try {
                int carGhostIndex = GetClosestGhostFrameIndex(playerCar.transform.position);
                int nextCp = 0;
                for (int i = 0; i < currentCheckpoints.Count; i++) {
                    if (currentCheckpoints[i] != null) {
                        int cpGhostIndex = GetClosestGhostFrameIndex(currentCheckpoints[i].transform.position);
                        if (cpGhostIndex <= carGhostIndex) {
                            nextCp = i + 1;
                        }
                    }
                }
                nextCheckpointIndex = nextCp;
            } catch { }
        }

        private static List<object> SerializeGhostFrames(List<GhostFrame> frames, List<float[]> corridorBounds = null)
        {
            List<object> data_frames = new List<object>();
            int k = 0;
            for (int i = 0; i < frames.Count; i += 5) {
                float lc = -3.0f, rc = 3.0f, so = 0.0f;
                if (corridorBounds != null && k < corridorBounds.Count && corridorBounds[k] != null && corridorBounds[k].Length >= 3) {
                    lc = corridorBounds[k][0];
                    rc = corridorBounds[k][1];
                    so = corridorBounds[k][2];
                }
                data_frames.Add(new {
                    t = (float)Math.Round(frames[i].Time, 3),
                    p = new float[] { frames[i].Position.x, frames[i].Position.y, frames[i].Position.z },
                    r = new float[] { frames[i].Rotation.x, frames[i].Rotation.y, frames[i].Rotation.z, frames[i].Rotation.w },
                    s = frames[i].Speed,
                    a = frames[i].ArmsUp,
                    b = frames[i].Braking,
                    lc = lc,
                    rc = rc,
                    so = so
                });
                k++;
            }
            return data_frames;
        }

        public static void PrepareGhostBinary(List<GhostFrame> frames, List<List<GhostFrame>> altGhosts, List<float[]> corridorBounds, string levelHash)
        {
            var data_frames = SerializeGhostFrames(frames, corridorBounds);
            var alt_ghost_list = new List<object>();
            if (altGhosts != null) {
                foreach (var ag in altGhosts) {
                    if (ag != null && ag.Count > 0) {
                        alt_ghost_list.Add(SerializeGhostFrames(ag, null));
                    }
                }
            }

            float authorTime = 0f;
            try { authorTime = LevelApi.CurrentLevel != null ? LevelApi.CurrentLevel.TimeAuthor : 0f; } catch { }
            var data = new {
                LevelHash = levelHash,
                AuthorTime = authorTime,
                FrameCount = data_frames.Count,
                Frames = data_frames,
                AltGhosts = alt_ghost_list
            };
            byte[] bytes = Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(data));
            lock (ghostLock) { currentGhostBinary = bytes; ghostReady = true; }
            try {
                if (!string.IsNullOrEmpty(levelHash) && levelHash != "Unknown" && data_frames.Count > 10) {
                    File.WriteAllBytes(GetGhostCachePath(levelHash), bytes);
                }
            } catch { }
        }

        private void OnApplicationQuit()
        {
            isShuttingDown = true;
            try { inputServer?.Close(); } catch { }
            try { telemetryClient?.Close(); } catch { }
            try { pointsTcpListener?.Stop(); } catch { }
        }

        public void OnDestroy()
        {
            isShuttingDown = true;
            try { inputServer?.Close(); } catch { }
            try { telemetryClient?.Close(); } catch { }
            try { pointsTcpListener?.Stop(); } catch { }
        }

        // =========================================================================
        // DIRECT INPUT PREFIX PATCHES (Bulletproof steering, braking, and arms-up)
        // =========================================================================

        [HarmonyPatch(typeof(New_ControlCar), "GetSteerActionButLimited")]
        public static class GetSteerActionButLimited_Patch {
            public static bool Prefix(New_ControlCar __instance, ref float __result) {
                if (EnableAi.Value && playerCar != null && __instance == playerCar && IsAiActive() && CurrentInput != null) {
                    __result = CurrentInput.Steering;
                    return false; // Skip original game computation, apply steering directly
                }
                return true;
            }
        }

        [HarmonyPatch(typeof(New_ControlCar), "GetBrakeAxis")]
        public static class GetBrakeAxis_Patch {
            public static bool Prefix(New_ControlCar __instance, ref float __result) {
                if (EnableAi.Value && playerCar != null && __instance == playerCar && IsAiActive() && CurrentInput != null) {
                    __result = CurrentInput.Brake;
                    return false;
                }
                return true;
            }
        }

        [HarmonyPatch(typeof(New_ControlCar), "GetBrakeHeld")]
        public static class GetBrakeHeld_Patch {
            public static bool Prefix(New_ControlCar __instance, ref bool __result) {
                if (EnableAi.Value && playerCar != null && __instance == playerCar && IsAiActive() && CurrentInput != null) {
                    __result = CurrentInput.Brake > 0.5f;
                    return false;
                }
                return true;
            }
        }

        [HarmonyPatch(typeof(New_ControlCar), "GetArmsUpAxis")]
        public static class GetArmsUpAxis_Patch {
            public static bool Prefix(New_ControlCar __instance, ref float __result) {
                if (EnableAi.Value && playerCar != null && __instance == playerCar && IsAiActive() && CurrentInput != null) {
                    __result = CurrentInput.ArmsUp;
                    return false;
                }
                return true;
            }
        }

        [HarmonyPatch(typeof(New_ControlCar), "GetArmsUpHeld")]
        public static class GetArmsUpHeld_Patch {
            public static bool Prefix(New_ControlCar __instance, ref bool __result) {
                if (EnableAi.Value && playerCar != null && __instance == playerCar && IsAiActive() && CurrentInput != null) {
                    __result = CurrentInput.ArmsUp > 0.5f;
                    return false;
                }
                return true;
            }
        }

        [HarmonyPatch(typeof(Steamworks.SteamClient), "RestartAppIfNecessary")]
        public static class SteamClient_RestartAppIfNecessary_Patch {
            public static bool Prefix(ref bool __result) {
                __result = false;
                return false; // Skip restart check so multiple instances don't quit
            }
        }

        [HarmonyPatch(typeof(SteamManager), "Awake")]
        public static class SteamManager_Awake_Patch {
            public static Exception Finalizer(Exception __exception) {
                if (__exception != null) {
                    staticLogger?.LogWarning($"[AI_DEBUG] Caught and handled SteamManager exception: {__exception.Message}");
                }
                return null;
            }
        }

        [HarmonyPatch(typeof(Instellingen), "ApplyGraphicsSettings")]
        public static class Instellingen_ApplyGraphicsSettings_Patch {
            public static bool Prefix(bool resolutionChanged) {
                string[] args = Environment.GetCommandLineArgs();
                if (winPosX >= 0 || args.Any(a => a.Equals("-windowed", StringComparison.OrdinalIgnoreCase))) {
                    Screen.SetResolution(winWidth, winHeight, FullScreenMode.Windowed);
                    return false; // Skip enforcing user fullscreen settings on multi-instance windowed replicas
                }
                return true;
            }
        }

        [HarmonyPatch(typeof(PressAnyKeyToStartGame), "Start")]
        public static class PressAnyKeyToStartGame_Start_Patch {
            public static void Postfix(PressAnyKeyToStartGame __instance) {
                Plugin.staticLogger?.LogInfo($"[AI_AUTO] PressAnyKeyToStartGame detected! Loading target scene immediately...");
                string target = string.IsNullOrEmpty(__instance.nextLevel) ? "3D_MainMenu" : __instance.nextLevel;
                SceneManager.LoadScene(target);
            }
        }
    }

    public class JsonInputData { public float[][] p; public float t; public float rew; public bool pause; public string track; public float speed; }

    public class UnityMainThreadDispatcher : MonoBehaviour {
        private static readonly Queue<Action> _executionQueue = new Queue<Action>();
        private static UnityMainThreadDispatcher _instance = null;
        public static UnityMainThreadDispatcher Instance() {
            if (_instance == null) {
                GameObject obj = new GameObject("UnityMainThreadDispatcher");
                _instance = obj.AddComponent<UnityMainThreadDispatcher>();
                DontDestroyOnLoad(obj);
            }
            return _instance;
        }
        public void Update() { lock (_executionQueue) { while (_executionQueue.Count > 0) _executionQueue.Dequeue().Invoke(); } }
        public void Enqueue(Action action) { lock (_executionQueue) _executionQueue.Enqueue(action); }
    }

    public class GhostVisualizer : MonoBehaviour {
        private LineRenderer line;
        private void Awake() {
            line = gameObject.AddComponent<LineRenderer>();
            line.useWorldSpace = true; line.startWidth = 1.0f; line.endWidth = 1.0f;
            line.material = new Material(Shader.Find("Sprites/Default"));
            line.startColor = Color.magenta; line.endColor = Color.magenta;
        }
        public void UpdateLine(List<Vector3> points) { line.positionCount = points.Count; line.SetPositions(points.ToArray()); }
        private void Update() {
            if (line != null) {
                line.enabled = Plugin.EnableAi.Value && Plugin.ShowGhostPath.Value;
            }
        }
    }



    public class TargetVisualizer : MonoBehaviour {
        private GameObject[] markers;
        private void Awake() {
            markers = new GameObject[4];
            for (int i = 0; i < 4; i++) {
                markers[i] = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                markers[i].name = $"TargetMarker_{i}";
                markers[i].transform.SetParent(this.transform);
                markers[i].transform.localScale = Vector3.one * 1.5f;
                Destroy(markers[i].GetComponent<SphereCollider>());
                Renderer r = markers[i].GetComponent<Renderer>();
                r.material = new Material(Shader.Find("Hidden/Internal-Colored"));
                r.material.color = i == 0 ? Color.yellow : Color.cyan;
            }
        }
        public void UpdateTargets(float[][] positions) {
            if (positions == null) return;
            for (int i = 0; i < markers.Length; i++) {
                if (i < positions.Length) {
                    markers[i].SetActive(true);
                    markers[i].transform.position = new Vector3(positions[i][0], positions[i][1], positions[i][2]);
                } else markers[i].SetActive(false);
            }
        }
        private void Update() { 
            bool show = Plugin.playerCar != null && Plugin.EnableAi.Value;
            foreach (var m in markers) {
                if (m != null) m.SetActive(show);
            }
        }
    }

    public class CheckpointHomingVisualizer : MonoBehaviour {
        private LineRenderer line;
        private void Awake() {
            line = gameObject.AddComponent<LineRenderer>();
            line.useWorldSpace = true;
            line.material = new Material(Shader.Find("Sprites/Default"));
            line.startColor = Color.yellow; line.endColor = Color.yellow;
            line.positionCount = 2;
        }
        public void UpdateHoming(Vector3 start, Vector3 end) {
            line.enabled = Plugin.ShowCpHomingLine.Value;
            if (!line.enabled) return;
            line.SetPositions(new Vector3[] { start, end });
        }
        private void Update() { 
            bool show = Plugin.playerCar != null && Plugin.EnableAi.Value && Plugin.ShowCpHomingLine.Value;
            line.enabled = show; 
            float width = Plugin.CpHomingLineWidth.Value;
            line.startWidth = width;
            line.endWidth = width;
        }
    }

    public class LidarVisualizer : MonoBehaviour {
        private LineRenderer[] lines;
        private static readonly Color HitColor = new Color(1f, 0.2f, 0.2f, 0.95f);   // Bright Red on barrier detection
        private static readonly Color ClearColor = new Color(0.1f, 1f, 0.4f, 0.45f); // Transparent Green on clear road

        private void Awake() {
            lines = new LineRenderer[9];
            for (int i = 0; i < 9; i++) {
                GameObject child = new GameObject($"LidarBeam_{i}");
                child.transform.SetParent(this.transform);
                LineRenderer lr = child.AddComponent<LineRenderer>();
                lr.useWorldSpace = true;
                lr.startWidth = 0.08f;
                lr.endWidth = 0.08f;
                lr.material = new Material(Shader.Find("Sprites/Default"));
                lr.startColor = ClearColor;
                lr.endColor = ClearColor;
                lines[i] = lr;
            }
        }

        public void UpdateBeams(Vector3 origin, Vector3[] rayDirs, float[] hitDists, float maxDist) {
            if (lines == null || rayDirs == null) return;
            bool enable = Plugin.EnableAi.Value && Plugin.ShowLidarRays.Value && Plugin.playerCar != null;
            for (int i = 0; i < lines.Length; i++) {
                if (lines[i] == null) continue;
                if (!enable || i >= rayDirs.Length) {
                    lines[i].enabled = false;
                    continue;
                }
                lines[i].enabled = true;
                lines[i].positionCount = 2;
                lines[i].SetPosition(0, origin);
                float d = (hitDists != null && i < hitDists.Length) ? hitDists[i] : maxDist;
                Vector3 endPos = origin + rayDirs[i] * d;
                lines[i].SetPosition(1, endPos);
                Color c = d < (maxDist - 0.5f) ? HitColor : ClearColor;
                lines[i].startColor = c;
                lines[i].endColor = c;
            }
        }

        private void Update() { 
            if (!Plugin.EnableAi.Value || !Plugin.ShowLidarRays.Value || Plugin.playerCar == null) {
                if (lines != null) {
                    foreach (var l in lines) if (l != null) l.enabled = false;
                }
            }
        }
    }

    public class AiInput {
        public float Steering; public float Brake; public float ArmsUp; public bool Reset; public bool RequestGhost;
        public int SpawnIndex;
        public float[][] TargetPositions; public float TrainingTime; public float Reward;
    }
}
