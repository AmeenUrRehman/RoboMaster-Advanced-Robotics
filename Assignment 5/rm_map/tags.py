"""Identifying the three tags and turning each into a horizontal bearing.

Detector: AprilTags (family tag36h11, IDs 1, 2, 3, black square 150 mm) found with OpenCV on the 720p stream, the
same detector as Phase 4 but for three IDs.  The tag centre in the picture is the intersection of the two diagonals
of the four sub-pixel corners (the projective centre of the square; the mean of the corners is not).

Bearing (brief N2):  beta = arctan((u0 - u) / alpha),   left of centre positive, as +y is.
u is the pixel column of the tag centre on the 1280-pixel-wide picture, u0 the column of the optical axis and
alpha the focal length in pixels.  The relative bearing of a tag is z = beta_i - beta_1 (angles subtracted, never
columns).

A second detector, DJI's own marker recognition (official vision markers, reported as a 0-1 horizontal position,
u = 1280 x_d), is available through the SDK as a fall-back; see robot_io.SdkIO.dji_markers().
"""
import math

import cv2
import numpy as np

WIDTH = 1280


def bearing(u, alpha, u0):
    """beta = arctan((u0 - u)/alpha), radians, left positive."""
    return math.atan((u0 - u) / alpha)


def centre_of_square(c):
    """Intersection of the diagonals c0-c2 and c1-c3 of the four corners (the projected square centre)."""
    p, r = c[0], c[2] - c[0]
    q, s = c[1], c[3] - c[1]
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-9:
        return c.mean(0)
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
    return p + t * r


class Detection:
    __slots__ = ('tag', 'u', 'v', 'side_px', 'corners')

    def __init__(self, tag, corners):
        self.tag, self.corners = tag, corners
        self.u, self.v = (float(x) for x in centre_of_square(corners))
        self.side_px = float(np.mean([np.linalg.norm(corners[i] - corners[(i + 1) % 4]) for i in range(4)]))


class TagDetector:
    """Finds tags 1, 2, 3 (by AprilTag ID) in one grey picture."""

    def __init__(self, ids=(1, 2, 3), family='tag36h11'):
        self.ids = {int(i): n + 1 for n, i in enumerate(ids)}        # AprilTag ID -> tag number 1, 2, 3
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, 'DICT_APRILTAG_' + family[3:]))
        mk = (cv2.aruco.DetectorParameters_create if hasattr(cv2.aruco, 'DetectorParameters_create')
              else cv2.aruco.DetectorParameters)
        fast, slow = mk(), mk()
        fast.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX       # about 6 ms per 720p frame
        slow.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG     # fall-back for blur/glare, about 80 ms
        slow.aprilTagQuadDecimate = 2.0
        self._d, self._fast, self._slow = d, fast, slow
        self._new = hasattr(cv2.aruco, 'ArucoDetector')
        if self._new:
            self._det_fast, self._det_slow = cv2.aruco.ArucoDetector(d, fast), cv2.aruco.ArucoDetector(d, slow)

    def _find(self, gray, slow):
        if self._new:
            return (self._det_slow if slow else self._det_fast).detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self._d, parameters=self._slow if slow else self._fast)

    def detect(self, gray):
        """{tag number: Detection} for every one of the three tags found."""
        out = {}
        for slow in (False, True):
            corners, ids, _ = self._find(gray, slow)
            if ids is not None:
                for c, i in zip(corners, ids.flatten()):
                    n = self.ids.get(int(i))
                    if n is not None and n not in out:
                        out[n] = Detection(n, c.reshape(4, 2).astype(np.float64))
            if len(out) == len(self.ids):
                break
        return out


def frame_bearings(dets, alpha, u0):
    """(beta1, beta2, beta3) in radians, or None unless all three tags are in this one picture."""
    if not all(k in dets for k in (1, 2, 3)):
        return None
    return tuple(bearing(dets[k].u, alpha, u0) for k in (1, 2, 3))


# ------------------------------------------------------------------------------------------------ simulator only
def make_tag_image(tag_id, family='tag36h11', px_per_cell=20, quiet_cells=2):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, 'DICT_APRILTAG_' + family[3:]))
    side = 8 * px_per_cell
    m = (cv2.aruco.drawMarker(d, tag_id, side) if hasattr(cv2.aruco, 'drawMarker')
         else cv2.aruco.generateImageMarker(d, tag_id, side))
    b = quiet_cells * px_per_cell
    return cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255)


def render_tags(K, size_wh, tags, background=150):
    """Grey picture of tags.  tags: list of (tag_img, corners_cam) where corners_cam (4x3) are the OUTER corners of
    the printed sheet (quiet zone included) in camera axes (x right, y down, z forward): top-left, top-right,
    bottom-right, bottom-left as seen from the camera."""
    w, h = size_wh
    out = np.full((h, w), background, np.uint8)
    for img, cc in tags:
        cc = np.asarray(cc, float)
        if np.any(cc[:, 2] <= 0.1):
            continue
        px = img.shape[0]
        uv = (K @ cc.T).T
        uv = (uv[:, :2] / uv[:, 2:3]).astype(np.float32)
        H = cv2.getPerspectiveTransform(np.array([[0, 0], [px, 0], [px, px], [0, px]], np.float32), uv)
        warped = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_AREA, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(img, 255), H, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        out[mask > 0] = warped[mask > 0]
    return out
