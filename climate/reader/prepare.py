"""Prepare an isolated reader copy only from an exact, locally supplied source."""
import argparse
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ORIGINAL = "06254e3a3f024d752e336e47948dfb83e56dafc07ff37f21d040560997a6b9cc"
BODY = """
  integer :: ic, row, month(2), m, ierr70
  real(wp) :: weights(2)
  real(wp) :: ss(14,70,2), om(14,70,2), gg(14,70,2), ll(16,70,2), oo(16,70,2)
  if (nb_sw/=14 .or. nb_lw/=16 .or. klev/=47) &
    call finish('column70','expected 14 SW, 16 LW, 47 model layers')
  month = [nmw1_m,nmw2_m]
  weights = [wgt1_m,wgt2_m]
  if (minval(month)<0 .or. maxval(month)>13) call finish('column70','month slot outside 0..13')
  do ic=1,kproma
    row=ilat(ic,krow)
    do m=1,2
      ss(:,:,m)=ext_v_s(:,:,row,month(m))
      om(:,:,m)=ssa_v_s(:,:,row,month(m))
      gg(:,:,m)=asy_v_s(:,:,row,month(m))
      ll(:,:,m)=ext_v_t(:,:,row,month(m))
      oo(:,:,m)=ssa_v_t(:,:,row,month(m))
    end do
    call column70(p_lim_clim,ppd_hl(ic,:),pp_fl(ic,:),weights,ss,om,gg,ll,oo, &
      paer_tau_sw_vr(ic,:,:),paer_piz_sw_vr(ic,:,:),paer_cg_sw_vr(ic,:,:),paer_tau_lw_vr(ic,:,:),ierr70)
    if (ierr70/=0) call finish('column70','bad pressures, optical dimensions or time weights')
  end do
"""
# Keep the original file IO but check each calendar read, including the pressure grid.
VALIDATE = """
  if (.not.all(p_lim(2:)>p_lim(:lev_clim)) .or. p_lim(1)<=0._wp) &
    call finish('column70','unordered source grid')
  if (.not.all(abs(p_lim-expected_pa)<=1.e-7_wp)) call finish('column70','source grid mismatch')
  if (.not.all(ext>=0._wp) .or. .not.all(ssa>=0._wp .and. ssa<=1._wp)) &
    call finish('column70','invalid extinction or albedo')
  if (.not.all(abs(sum(ext,dim=2)-aod)<1.e-10_wp)) call finish('column70','column checksum')
"""


def prepare(source, dest, pressure):
    original = source.read_bytes()
    if hashlib.sha256(original).hexdigest() != ORIGINAL:
        raise ValueError("unexpected model source")
    if dest.exists() or dest.resolve().is_relative_to(source.resolve().parent):
        raise ValueError("use a new destination outside the model source")
    text = original.decode("ascii")
    kernel = (HERE/"column70.f90").read_text(encoding="ascii")
    if len(pressure)!=71:
        raise ValueError("need 71 pressure interfaces")
    constants = "  real(wp), parameter :: expected_pa(71) = [ &\n" + ", &\n".join(
        "    %.16e_wp" % v for v in pressure) + " ]\n"
    text, n = re.subn(r"lev_clim=40\b", "lev_clim=70\n"+constants.rstrip(), text)
    if n!=1:
        raise ValueError("unexpected grid declaration")
    pos = text.index("SUBROUTINE add_aop_volc (")
    start = text.index("! !LOCAL VARIABLES",pos)
    stop = text.index("END SUBROUTINE add_aop_volc",start)
    after = text.index("\n",stop)
    text = text[:start]+BODY+text[stop:after]+"\n\n"+kernel+text[after:]
    if text.count("ierr)")!=9:
        raise ValueError("unexpected IO calls")
    text = text.replace("ierr)", "ierr)\n     if (ierr/=0) call finish('column70','missing optical variable')")
    for kind in ("sw","ir"):
        end = "END SUBROUTINE aero_read_opt_volc_"+kind
        if text.count(end)!=1:
            raise ValueError("cannot locate reader end")
        extra = ("  if (.not.all(abs(asy)<=1._wp)) call finish('column70','invalid asymmetry')\n"
                 if kind=="sw" else "")
        text = text.replace(end, VALIDATE+extra+end)
    if any(len(s)>132 for s in text.splitlines() if not s.strip().startswith("!")):
        raise ValueError("free-form line too long")
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/"mo_aero_volc.f90").open("x",encoding="ascii",newline="\n") as f:
        f.write(text)


if __name__=="__main__":
    import sys
    sys.path.insert(0,str(HERE.parent))
    from native import P
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("dest",type=Path)
    a = ap.parse_args()
    prepare(a.source,a.dest,P)
