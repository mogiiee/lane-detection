#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
4-lane assignment for fixed traffic cameras (NO YOLOP).

Lane numbering (your rule):
  Lane 1 = next to dashed center split
  Lane 2 = next lane over
  Lane 3 = next lane over
  Lane 4 = next to outer solid shoulder

Pipeline:
  - One-time 4-click calibration defines BEV between dashed center and outer solid.
  - In BEV: build paint mask (white/yellow) + Canny + Hough => collect near-vertical segments.
  - Score dashed candidates by on/off switches; choose center dashed near mid,
    then find up to 3 interior dashed lines inside the span (weighted clustering).
    Fallback: split the span into 4 equal bands if marks are weak.
  - Vehicle detection via your vehicles.pt (Ultralytics first, YOLOv5 hub fallback).
  - ALWAYS saves <video_stem>_output.mp4 (or webcam_output_<ts>.mp4).

Click order for calibration (window guides you):
  1) Dashed center split NEAR BOTTOM
  2) OUTER SOLID (shoulder) NEAR BOTTOM
  3) SAME OUTER SOLID HIGHER UP (toward TOP)
  4) SAME DASHED center split HIGHER UP (toward TOP)
"""

import argparse, json, os, sys, time, warnings
import cv2, numpy as np, torch
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
cv2.setNumThreads(0)

# -------------------- utils --------------------
def put_text(img, s, org, scale=0.7, color=(255,255,255), bg=(0,0,0), th=2):
    (w,h), base = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x,y = org
    cv2.rectangle(img, (x, y-h-base), (x+w+4, y+base), bg, -1)
    cv2.putText(img, s, (x+2, y-2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)

def color_lane(k): return ((37*k)%255, (97*k)%255, (177*k)%255)

def warp_pts(M, pts):
    pts = np.asarray(pts, np.float32).reshape(-1,1,2)
    return cv2.perspectiveTransform(pts, M).reshape(-1,2)

def x_at_y(line, y):
    x1,y1,x2,y2 = line
    if y2 == y1: return x1
    return int(x1 + (y - y1) * (x2 - x1) / (y2 - y1))

# -------------------- vehicle detector --------------------
class VehicleDetector:
    def __init__(self, weights, device, conf=0.45, iou=0.45, imgsz=640, max_det=400):
        self.weights, self.device = weights, device
        self.conf, self.iou, self.imgsz, self.max_det = conf, iou, imgsz, max_det
        self.backend, self.names, self.model = None, {}, None

    def _ensure_loaded(self):
        if self.model is not None: return
        try:
            from ultralytics import YOLO as UY
            self.model = UY(self.weights)
            _ = self.model.predict(np.zeros((self.imgsz,self.imgsz,3), np.uint8),
                                   conf=self.conf, iou=self.iou, max_det=self.max_det,
                                   verbose=False, device=(0 if self.device.type=="cuda" else "cpu"))
            self.backend = "ultralytics"
            self.names = getattr(self.model, "names", {}) or {}
            print("[INFO] Detector backend: Ultralytics")
        except Exception:
            self.backend = "yolov5_hub"
            self.model = torch.hub.load('ultralytics/yolov5','custom',path=self.weights,source='github')
            self.model.to(self.device)
            self.model.conf, self.model.iou, self.model.max_det = self.conf, self.iou, self.max_det
            self.names = getattr(self.model, "names", {})
            print("[INFO] Detector backend: YOLOv5 hub (fallback)")

    def infer(self, frame_bgr):
        self._ensure_loaded()
        out=[]
        if self.backend == "ultralytics":
            rs = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                    max_det=self.max_det, verbose=False,
                                    device=(0 if self.device.type=="cuda" else "cpu"))
            b = None if not rs else rs[0].boxes
            if b is None or len(b)==0: return out
            xyxy=b.xyxy.cpu().numpy(); conf=b.conf.cpu().numpy(); cls=b.cls.cpu().numpy().astype(int)
            names = self.names or getattr(rs[0],"names",{}) or {}
            for bb,cf,ci in zip(xyxy,conf,cls):
                out.append({"xyxy":tuple(map(float,bb)),"conf":float(cf),"name":names.get(int(ci),f"id{ci}")})
        else:
            rs = self.model(frame_bgr, size=self.imgsz)
            arr = rs.xyxy[0].cpu().numpy() if rs is not None and len(rs)>0 else []
            for row in arr:
                x1,y1,x2,y2,cf,ci=row[:6]; ci=int(ci)
                out.append({"xyxy":(float(x1),float(y1),float(x2),float(y2)),
                            "conf":float(cf),"name":self.names.get(ci,f"id{ci}")})
        return out

# -------------------- calibration (4 clicks) --------------------
def click_four_points(frame, save_json):
    steps = [
        "1/4 Click DASHED center split NEAR BOTTOM",
        "2/4 Click OUTER SOLID (shoulder) NEAR BOTTOM",
        "3/4 Click SAME OUTER SOLID HIGHER UP (toward TOP)",
        "4/4 Click SAME DASHED center split HIGHER UP (toward TOP)",
    ]
    pts=[]; show = frame.copy()
    def cb(event,x,y,flags,param):
        nonlocal pts, show
        if event==cv2.EVENT_LBUTTONDOWN and len(pts)<4:
            pts.append([x,y]); cv2.circle(show,(x,y),6,(0,255,255),-1)
    cv2.namedWindow("Calibrate: 4 clicks")
    cv2.setMouseCallback("Calibrate: 4 clicks", cb)
    while True:
        disp = show.copy()
        msg = steps[len(pts)] if len(pts)<4 else "Done! Close window or press q/ESC"
        put_text(disp, msg, (12, 28), 0.7)
        cv2.imshow("Calibrate: 4 clicks", disp)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord('q')): break
        if len(pts)==4:
            cv2.line(show, tuple(pts[0]), tuple(pts[3]), (0,255,255), 2)  # dashed preview
            cv2.line(show, tuple(pts[1]), tuple(pts[2]), (0,255,0), 2)    # outer preview
    cv2.destroyWindow("Calibrate: 4 clicks")
    if len(pts)!=4: raise RuntimeError("Calibration aborted (need 4 clicks).")

    src = np.float32([pts[0], pts[1], pts[2], pts[3]])  # dashedB, outerB, outerT, dashedT
    BW, BH = 1000, 700   # a bit wider for 4 lanes
    dst = np.float32([[0,BH-1],[BW-1,BH-1],[BW-1,0],[0,0]])  # dashed -> x=0, outer -> x=BW-1
    json.dump({"src":src.tolist(),"BW":BW,"BH":BH}, open(save_json,"w"), indent=2)
    print(f"[INFO] Saved homography to {save_json}")
    M=cv2.getPerspectiveTransform(src,dst); Minv=cv2.getPerspectiveTransform(dst,src)
    return M, Minv, (BW,BH)

def load_homog_compat(json_path, default_w=1000, default_h=700):
    d = json.load(open(json_path,"r"))
    if "src" not in d: raise KeyError("homog json missing 'src'")
    src = np.float32(d["src"])
    BW = int(d["BW"]) if "BW" in d else int(d.get("bev_w", default_w))
    BH = int(d["BH"]) if "BH" in d else int(d.get("bev_h", default_h))
    dst = np.float32([[0,BH-1],[BW-1,BH-1],[BW-1,0],[0,0]])
    M   = cv2.getPerspectiveTransform(src,dst)
    Minv= cv2.getPerspectiveTransform(dst,src)
    return M, Minv, (BW,BH)

# -------------------- lane marks in BEV --------------------
def lane_mark_mask(bev):
    hls=cv2.cvtColor(bev,cv2.COLOR_BGR2HLS); H,L,S=cv2.split(hls)
    white=(L>185)&(S<140); yellow=(H>15)&(H<40)&(S>80)&(L>110)
    m=((white|yellow).astype(np.uint8)*255)
    e=cv2.Canny(m,60,140)
    m=cv2.bitwise_or(m,e)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)),1)
    return m

def hough_vertical(edge, min_len_frac=0.25, angle_deg=15):
    H,W=edge.shape
    lines=cv2.HoughLinesP(edge,1,np.pi/180,threshold=90,minLineLength=int(min_len_frac*H),maxLineGap=25)
    out=[]
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0,:]:
            dx,dy=abs(x2-x1),abs(y2-y1)
            if dx==0 and dy==0: continue
            ang=np.degrees(np.arctan2(dy,dx))  # 90 ~ vertical
            if ang>=90-angle_deg: out.append((x1,y1,x2,y2))
    return out

def dashed_score(mask, line, samples=16):
    """Higher = more dashed (more on/off switches)."""
    H,W=mask.shape; y0=int(0.35*H); y1=H-1
    last=None; switches=0
    for t in np.linspace(y0,y1,samples):
        x=x_at_y(line,int(t)); x=np.clip(x,0,W-1)
        col = mask[int(t)-2:int(t)+3, max(0,x-2):min(W,x+3)]
        cur = 1 if np.any(col>0) else 0
        if last is None: last=cur
        elif cur!=last: switches+=1; last=cur
    return switches

def cluster_centers_1d(xs, eps=28, topk=None, weights=None):
    if not xs: return []
    xs = np.array(sorted(xs), dtype=np.float32)
    if weights is None:
        w = np.ones_like(xs)
    else:
        # reorder weights to match sorted xs
        order = np.argsort(xs)
        w = np.array(weights)[order]
    groups=[[xs[0]]]; wg=[[w[0]]]
    for i in range(1,len(xs)):
        if abs(xs[i]-groups[-1][-1])<=eps:
            groups[-1].append(xs[i]); wg[-1].append(w[i])
        else:
            groups.append([xs[i]]); wg.append([w[i]])
    ctr = [int(round(np.average(g, weights=wg[i]))) for i,g in enumerate(groups)]
    ctr = sorted(ctr)
    if topk and len(ctr)>topk:
        totals=[sum(wg[i]) for i in range(len(ctr))]
        order=np.argsort(totals)[::-1][:topk]
        ctr = sorted([ctr[i] for i in order])
    return ctr

def pick_markers_4lanes(mask, BW, dashed_lines, outer_on_right=True):
    """
    Return boundaries (BEV x positions):
      center dashed (cx), interior dashed list (mx_list up to 3), outer solid (ox).
    """
    if not dashed_lines:
        return None, [], None
    xs=[x for (ln,x,sc) in dashed_lines]
    ws=[sc for (ln,x,sc) in dashed_lines]
    mid = BW//2
    cx = min(xs, key=lambda x: abs(x-mid))  # center dashed near mid

    # keep dashed marks inside the carriageway span (from cx toward outer)
    inside = [(x,s) for (x,s) in zip(xs,ws) if (x>cx if outer_on_right else x<cx)]
    if inside:
        ixs  = [x for (x,_) in inside]
        iwts = [s for (_,s) in inside]
        cents = cluster_centers_1d(ixs, eps=max(20,BW//60), topk=3, weights=iwts)
    else:
        cents = []

    # If fewer than 3 interior dashed positions, fill with equal spacing
    ox = BW-1 if outer_on_right else 0
    target = [
        int(cx + 0.25*(ox-cx)) if outer_on_right else int(cx - 0.25*(cx-ox)),
        int(cx + 0.50*(ox-cx)) if outer_on_right else int(cx - 0.50*(cx-ox)),
        int(cx + 0.75*(ox-cx)) if outer_on_right else int(cx - 0.75*(cx-ox)),
    ]
    mx_list = sorted(cents)
    # Insert missing ones by snapping to target thirds/quarters
    while len(mx_list) < 3:
        # add the target position farthest from existing picks
        candidates = [t for t in target if t not in mx_list]
        if not candidates:
            break
        # choose the candidate that maximizes min distance to current picks
        def min_dist(v, arr): 
            return min([abs(v-a) for a in arr]) if arr else 1e9
        best = max(candidates, key=lambda v: min_dist(v, mx_list))
        mx_list.append(best)
        mx_list = sorted(mx_list)

    # ensure order from inner->outer
    if outer_on_right:
        mx_list = [x for x in mx_list if cx <= x <= ox]
    else:
        mx_list = [x for x in mx_list if ox <= x <= cx]
        mx_list = sorted(mx_list, reverse=True)
    return cx, mx_list[:3], ox

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser("4-lane assignment (center dashed + three interior dashed + outer solid)")
    ap.add_argument("--real_time", type=int, choices=[0,1], default=0)
    ap.add_argument("--video_path", type=str, default=None)
    ap.add_argument("--vehicles_weights", type=str, default="vehicles.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--det_conf", type=float, default=0.45)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--view", action="store_true"); ap.add_argument("--no-view", dest="view", action="store_false"); ap.set_defaults(view=True)
    ap.add_argument("--homog_json", type=str, default="homog_oncoming.json")
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--flip_sides", type=int, default=0, help="1 if the OUTER solid is on the LEFT in the image")
    args = ap.parse_args()

    # open source & output path
    if args.real_time == 0:
        if not args.video_path:
            print("[ERROR] Provide --video_path"); sys.exit(2)
        cap = cv2.VideoCapture(args.video_path)
        stem, ext = os.path.splitext(args.video_path)
        save_path = f"{stem}_output{ext}"
    else:
        cap = cv2.VideoCapture(0)
        save_path = f"webcam_output_{int(time.time())}.mp4"

    if not cap.isOpened(): raise RuntimeError("Cannot open source")
    ok, frame0 = cap.read()
    if not ok: raise RuntimeError("Failed to read first frame.")
    H,W = frame0.shape[:2]

    # homography
    if args.recalibrate or not os.path.isfile(args.homog_json):
        print("[INFO] Calibration window will open. Click in this order:")
        print(" 1) DASHED center split NEAR BOTTOM")
        print(" 2) OUTER SOLID (shoulder) NEAR BOTTOM")
        print(" 3) SAME OUTER SOLID HIGHER UP (toward TOP)")
        print(" 4) SAME DASHED center split HIGHER UP")
        M, Minv, (BW,BH) = click_four_points(frame0, args.homog_json)
    else:
        M, Minv, (BW,BH) = load_homog_compat(args.homog_json)
        print(f"[INFO] Loaded homography from {args.homog_json} (BW={BW}, BH={BH})")

    # writer (always save)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(save_path, fourcc, float(fps), (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output file: {save_path}")
    print(f"[INFO] Writing to: {save_path}")

    # detector
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = VehicleDetector(args.vehicles_weights, device, conf=args.det_conf, iou=args.iou, imgsz=args.imgsz)

    outer_on_right = (args.flip_sides == 0)

    # processing loop
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if args.real_time==0 else None
    pbar = tqdm(total=total, dynamic_ncols=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break

            # BEV + lane mark extraction
            bev = cv2.warpPerspective(frame, M, (BW,BH), flags=cv2.INTER_LINEAR)
            mask = lane_mark_mask(bev)
            lines = hough_vertical(mask, min_len_frac=0.22, angle_deg=15)

            # dashed candidates with scores
            dashed_candidates=[]
            for ln in lines:
                sc = dashed_score(mask, ln)
                if sc >= 2:  # has on/off transitions
                    x = x_at_y(ln, BH-1)
                    dashed_candidates.append((ln, x, sc))

            # pick markers
            cx, mx_list, ox = pick_markers_4lanes(mask, BW, dashed_candidates, outer_on_right=outer_on_right)

            # derive 4 lane bands in BEV
            if cx is not None and ox is not None:
                # ensure we have 3 interior boundaries
                if len(mx_list) < 3:
                    # fill with equal quarters between cx and ox
                    fill_targets = [
                        int(cx + 0.25*(ox-cx)) if outer_on_right else int(cx - 0.25*(cx-ox)),
                        int(cx + 0.50*(ox-cx)) if outer_on_right else int(cx - 0.50*(cx-ox)),
                        int(cx + 0.75*(ox-cx)) if outer_on_right else int(cx - 0.75*(cx-ox)),
                    ]
                    # add missing targets
                    for t in fill_targets:
                        if len(mx_list) >= 3: break
                        # avoid near-duplicates
                        if all(abs(t - m) > max(18, BW//60) for m in mx_list):
                            mx_list.append(t)
                    mx_list = sorted(mx_list) if outer_on_right else sorted(mx_list, reverse=True)

                # boundaries from inner->outer
                if outer_on_right:
                    xs = [cx] + sorted(mx_list)[:3] + [ox]
                else:
                    xs = [ox] + sorted(mx_list, reverse=True)[:3] + [cx]
            else:
                xs = [0, BW//4, BW//2, 3*BW//4, BW-1]  # very weak marks fallback

            # paint lanes on original frame
            viz = frame.copy()
            lane_bev = []
            for i in range(4):
                x0,x1 = xs[i], xs[i+1]
                poly = np.float32([[x0,BH-1],[x1,BH-1],[x1,int(BH*0.25)],[x0,int(BH*0.25)]])
                lane_bev.append(poly)
                poly_img = warp_pts(Minv, poly).astype(np.int32)
                cv2.fillPoly(viz, [poly_img], color_lane(i+1))
                mid_bev = np.float32([[(x0+x1)//2, int(BH*0.92)]])
                mid_img = warp_pts(Minv, mid_bev)[0]
                cv2.putText(viz, f"Lane {i+1}", (int(mid_img[0])-36, int(mid_img[1])-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

            # vehicle detect + assign
            dets = det.infer(frame)
            bounds = xs[:]  # 5 numbers
            # If outer is on the left, create mirrored bounds for assignment
            if not outer_on_right:
                bounds_m = [BW-1 - b for b in bounds[::-1]]  # increasing order
                b = bounds_m
            else:
                b = bounds

            for d in dets:
                x1b,y1b,x2b,y2b = d["xyxy"]
                cxp, cyp = int((x1b+x2b)/2), int(y2b)-2
                bx, by = warp_pts(M, np.float32([[(cxp, cyp)]]))[0]
                if not outer_on_right:
                    bx = BW - 1 - bx
                lane = 0
                if   b[0] <= bx < b[1]: lane=1
                elif b[1] <= bx < b[2]: lane=2
                elif b[2] <= bx < b[3]: lane=3
                elif b[3] <= bx <= b[4]: lane=4
                col = color_lane(lane if lane>0 else 9)
                cv2.rectangle(viz,(int(x1b),int(y1b)),(int(x2b),int(y2b)),col,2)
                put_text(viz, f"{d['name']} {d['conf']:.2f} | L{lane if lane>0 else '?'}",
                         (int(x1b), max(18,int(y1b))), 0.55)

            put_text(viz, f"lanes=4 dets={len(dets)}", (10,26))
            out = cv2.addWeighted(viz, 0.35, frame, 0.65, 0)
            if args.view:
                cv2.imshow("4-lane assignment (center anchored)", out)
                if cv2.waitKey(1) & 0xFF in (27, ord('q')): break
            writer.write(out)
            if pbar.total is not None: pbar.update(1)
    finally:
        if pbar is not None: pbar.close()
        cap.release(); writer.release(); cv2.destroyAllWindows()
        print(f"[INFO] Saved: {save_path}")

if __name__ == "__main__":
    main()