! Internal procedure. The host defines the double-precision real kind wp.
subroutine column70(edges, dp, pmid, weights, sw, ssa, asym, lw, lssa, &
                    background, albedo, phase, infrared, status)
  implicit none
  real(wp), intent(in) :: edges(71), dp(:), pmid(:), weights(2)
  real(wp), intent(in) :: sw(14,70,2), ssa(14,70,2), asym(14,70,2)
  real(wp), intent(in) :: lw(16,70,2), lssa(16,70,2)
  real(wp), intent(inout) :: background(:,:), albedo(:,:), phase(:,:), infrared(:,:)
  integer, intent(out) :: status
  integer :: i, k, j, n, m, start_bin
  real(wp) :: p0, p1, left, right, part, scale
  real(wp) :: e(14), s(14), g(14), a(16), add(14), sc(14), total_s(14)
  status = 1
  n = size(dp)
  if (size(pmid)/=n .or. n<1) return
  if (any(shape(background)/=[n,14]) .or. any(shape(albedo)/=[n,14])) return
  if (any(shape(phase)/=[n,14]) .or. any(shape(infrared)/=[n,16])) return
  if (.not.all(edges(2:)>edges(:70)) .or. edges(1)<=0._wp) return
  if (.not.all(dp>0._wp) .or. .not.all(weights>=0._wp)) return
  if (abs(sum(weights)-1._wp)>1.e-10_wp) return
  ! The integration assumes p_half(top)=0 Pa, with dp and pmid top first.
  p0 = 0._wp
  do k=1,n
    p1 = p0 + dp(k)
    if (.not.(pmid(k)>p0 .and. pmid(k)<p1)) return
    p0 = p1
  end do
  status = 0
  start_bin = 1
  p0 = 0._wp
  do k=1,n
    p1 = p0+dp(k)
    j = n+1-k
    do while (start_bin<70)
      if (edges(start_bin+1)>p0) exit
      start_bin = start_bin+1
    end do
    e = 0._wp
    s = 0._wp
    g = 0._wp
    a = 0._wp
    do i=start_bin,70
      if (edges(i)>=p1) exit
      left = max(edges(i),p0)
      right = min(edges(i+1),p1)
      if (right<=left) cycle
      part = log(right/left)/log(edges(i+1)/edges(i))
      do m=1,2
        scale = part*weights(m)
        add = scale*sw(:,i,m)
        sc = add*ssa(:,i,m)
        e = e+add
        s = s+sc
        g = g+sc*asym(:,i,m)
        a = a+scale*lw(:,i,m)*(1._wp-lssa(:,i,m))
      end do
    end do
    ! Background arrays are bottom first. Update ratios only for active bands.
    total_s = background(j,:)*albedo(j,:)+s
    where (e>0._wp .and. total_s>0._wp)
      phase(j,:) = (background(j,:)*albedo(j,:)*phase(j,:)+g)/total_s
    elsewhere (e>0._wp)
      phase(j,:) = 0._wp
    end where
    where (e>0._wp)
      background(j,:) = background(j,:)+e
      albedo(j,:) = total_s/background(j,:)
    end where
    infrared(j,:) = infrared(j,:)+a
    p0 = p1
  end do
end subroutine column70
