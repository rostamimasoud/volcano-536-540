! Standalone harness for column70. No host model or external libraries.
program test_columns
  implicit none
  integer, parameter :: wp=kind(1.0d0)
  real(wp) :: edges(71), dp(47), mid(47), weight(2)
  real(wp) :: sw(14,70,2), ssa(14,70,2), asym(14,70,2), lw(16,70,2), lssa(16,70,2)
  real(wp) :: out(47,58), expected(47,58), largest
  integer :: i,n,status
  read(*,*) n
  if (n<1) error stop 1
  largest = 0._wp
  do i=1,n
    read(*,*) edges
    read(*,*) dp
    read(*,*) mid
    read(*,*) weight
    read(*,*) sw
    read(*,*) ssa
    read(*,*) asym
    read(*,*) lw
    read(*,*) lssa
    read(*,*) out
    read(*,*) expected
    call column70(edges,dp,mid,weight,sw,ssa,asym,lw,lssa, &
                  out(:,1:14),out(:,15:28),out(:,29:42),out(:,43:58),status)
    if (status/=0) error stop 2
    if (.not.all(abs(out-expected)<2.e-12_wp)) error stop 3
    largest = max(largest,maxval(abs(out-expected)))
  end do
  print *, "Passed", n, " independent columns. Largest absolute difference", largest
contains
  include 'column70.f90'
end program test_columns
